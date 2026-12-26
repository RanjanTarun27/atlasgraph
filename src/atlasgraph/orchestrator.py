"""AtlasGraph stateful multi-agent workflow orchestrator with HITL, parallel workers, and time-travel replay."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import urlparse

from atlasgraph.checkpoint import SQLiteCheckpointer
from atlasgraph.llm import LLMProvider, LocalHeuristicProvider
from atlasgraph.memory import SemanticMemoryStore
from atlasgraph.models import (
    BudgetTracker,
    Citation,
    CritiqueVerdict,
    EvidenceItem,
    InterruptRequest,
    NodeEvent,
    ResearchPlan,
    ResearchState,
    RunConfig,
    SubTask,
    VerificationReport,
    WorkflowStatus,
)
from atlasgraph.tools import LocalCorpusSearchTool, ToolRegistry

GuardrailHook = Callable[[str, str, dict[str, Any]], dict[str, Any]]
EventHook = Callable[[NodeEvent, ResearchState], None]


class AtlasGraphOrchestrator:
    """
    Stateful Supervisor -> Planner -> HITL Gate -> Parallel Researchers ->
    Verifier -> Critic -> (Replan Loop | Synthesizer) workflow engine.
    """

    def __init__(
        self,
        *,
        llm: LLMProvider | None = None,
        tool_registry: ToolRegistry | None = None,
        checkpointer: SQLiteCheckpointer | None = None,
        memory: SemanticMemoryStore | None = None,
        config: RunConfig | None = None,
        guardrail_hook: GuardrailHook | None = None,
        event_hook: EventHook | None = None,
    ) -> None:
        self.llm = llm or LocalHeuristicProvider()
        self.config = config or RunConfig()
        self.checkpointer = checkpointer or SQLiteCheckpointer(":memory:")
        self.memory = memory or SemanticMemoryStore(":memory:")
        self.guardrail_hook = guardrail_hook
        self.event_hook = event_hook

        if tool_registry is not None:
            self.tools = tool_registry
        else:
            self.tools = ToolRegistry()
            corpus = LocalCorpusSearchTool()
            self.tools.register(
                "web_search",
                corpus.search,
                description="Search indexed technical research corpus using BM25 ranking.",
            )

    def run(self, query: str, *, thread_id: str | None = None) -> ResearchState:
        """Start a new research workflow thread."""
        kwargs: dict[str, Any] = {"query": query}
        if thread_id:
            kwargs["thread_id"] = thread_id
        state = ResearchState(
            **kwargs,
            budget=BudgetTracker(
                max_iterations=self.config.max_iterations,
                max_tool_calls=self.config.max_tool_calls,
                max_tokens=self.config.max_tokens,
                max_cost_usd=self.config.max_cost_usd,
            ),
        )
        cp = self.checkpointer.save(state, node="init")
        return self._execute_loop(state, last_cp_id=cp.checkpoint_id, start_node="memory_recall")

    def resume(
        self,
        thread_id: str,
        *,
        approved: bool,
        feedback: str | None = None,
    ) -> ResearchState:
        """Resume a workflow paused at a human-in-the-loop approval interrupt."""
        cp, state = self.checkpointer.load_latest(thread_id)
        if state.status != WorkflowStatus.AWAITING_APPROVAL:
            raise ValueError(
                f"Thread '{thread_id}' is in status '{state.status.value}', not awaiting approval."
            )
        state.pending_interrupt = None
        state.approval_feedback = feedback
        if not approved:
            state.approved = False
            state.status = WorkflowStatus.FAILED
            state.error = feedback or "Workflow rejected by human reviewer."
            self._record_event(state, "hitl_gate", "rejected", 0.0, state.error)
            self.checkpointer.save(state, node="hitl_gate", parent_checkpoint_id=cp.checkpoint_id)
            return state

        state.approved = True
        self._record_event(state, "hitl_gate", "approved", 0.0, feedback or "Plan approved.")
        cp2 = self.checkpointer.save(state, node="hitl_gate", parent_checkpoint_id=cp.checkpoint_id)
        return self._execute_loop(state, last_cp_id=cp2.checkpoint_id, start_node="research")

    def replay(
        self,
        checkpoint_id: str,
        *,
        fork_thread_id: str | None = None,
        override_query: str | None = None,
        auto_approve: bool = True,
    ) -> ResearchState:
        """Time-travel replay from any historical checkpoint onto a new forked thread."""
        origin_cp, origin_state = self.checkpointer.load(checkpoint_id)
        fork_state = origin_state.model_copy(deep=True)
        fork_state.thread_id = fork_thread_id or f"{origin_state.thread_id}_fork_{checkpoint_id[-6:]}"
        if override_query:
            fork_state.query = override_query
        if auto_approve:
            fork_state.approved = True
            fork_state.pending_interrupt = None

        next_node_map = {
            "init": "memory_recall",
            "memory_recall": "plan",
            "plan": "hitl_gate",
            "hitl_gate": "research",
            "research": "verify",
            "verify": "critique",
            "critique": "synthesize",
            "synthesize": "synthesize",
        }
        start_node = next_node_map.get(origin_cp.node, "plan")
        cp = self.checkpointer.save(
            fork_state,
            node=f"replay_from:{origin_cp.node}",
            parent_checkpoint_id=origin_cp.checkpoint_id,
        )
        return self._execute_loop(fork_state, last_cp_id=cp.checkpoint_id, start_node=start_node)

    def _execute_loop(
        self,
        state: ResearchState,
        *,
        last_cp_id: str,
        start_node: str,
    ) -> ResearchState:
        next_node: str | None = start_node
        while next_node is not None:
            budget_err = state.budget.check_exceeded()
            if budget_err:
                state.status = WorkflowStatus.BUDGET_EXCEEDED
                state.error = budget_err
                self._record_event(state, next_node, "budget_exceeded", 0.0, budget_err)
                self.checkpointer.save(state, node=next_node, parent_checkpoint_id=last_cp_id)
                return state

            state.current_node = next_node
            try:
                if next_node == "memory_recall":
                    next_node = self._node_memory_recall(state)
                elif next_node == "plan":
                    next_node = self._node_plan(state)
                elif next_node == "hitl_gate":
                    next_node = self._node_hitl_gate(state)
                elif next_node == "research":
                    next_node = self._node_research(state)
                elif next_node == "verify":
                    next_node = self._node_verify(state)
                elif next_node == "critique":
                    next_node = self._node_critique(state)
                elif next_node == "synthesize":
                    next_node = self._node_synthesize(state)
                else:
                    raise ValueError(f"Unknown workflow node: {next_node}")
            except Exception as exc:  # noqa: BLE001
                state.status = WorkflowStatus.FAILED
                state.error = str(exc)
                self._record_event(state, state.current_node, "error", 0.0, str(exc))
                self.checkpointer.save(state, node=state.current_node, parent_checkpoint_id=last_cp_id)
                return state

            cp = self.checkpointer.save(state, node=state.current_node, parent_checkpoint_id=last_cp_id)
            last_cp_id = cp.checkpoint_id
            if state.status == WorkflowStatus.AWAITING_APPROVAL:
                state.pending_interrupt = InterruptRequest(
                    thread_id=state.thread_id,
                    checkpoint_id=cp.checkpoint_id,
                    reason=(
                        "High-risk research plan requires human approval before tool execution."
                        if state.plan and state.plan.risk_level == "high"
                        else "Workflow configured for mandatory human approval before execution."
                    ),
                    stage="hitl_gate",
                    payload={
                        "query": state.query,
                        "risk_level": state.plan.risk_level if state.plan else "unknown",
                        "subtasks": [t.model_dump() for t in state.plan.subtasks] if state.plan else [],
                    },
                )
                return state
        return state

    def _apply_guardrail(self, stage: str, text: str, context: dict[str, Any]) -> tuple[bool, str, str]:
        if not self.guardrail_hook:
            return True, text, ""
        result = self.guardrail_hook(stage, text, context)
        allowed = bool(result.get("allowed", True))
        sanitized = str(result.get("text", text))
        reason = str(result.get("reason", ""))
        return allowed, sanitized, reason

    def _record_event(
        self,
        state: ResearchState,
        node: str,
        status: str,
        duration_ms: float,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        event = NodeEvent(
            node=node,
            status=status,
            duration_ms=round(duration_ms, 3),
            summary=summary,
            metadata=metadata or {},
        )
        state.events.append(event)
        if self.event_hook:
            self.event_hook(event, state)

    def _node_memory_recall(self, state: ResearchState) -> str:
        start = time.perf_counter()
        allowed, clean_query, reason = self._apply_guardrail("input", state.query, {"thread_id": state.thread_id})
        if not allowed:
            raise PermissionError(f"Input blocked by security guardrail: {reason}")
        state.query = clean_query

        if self.config.use_memory:
            state.memory_hits = self.memory.search(state.query, top_k=3)
        elapsed = (time.perf_counter() - start) * 1000
        self._record_event(
            state,
            "memory_recall",
            "ok",
            elapsed,
            f"Retrieved {len(state.memory_hits)} semantic memory hits.",
        )
        return "plan"

    def _node_plan(self, state: ResearchState) -> str:
        start = time.perf_counter()
        state.status = WorkflowStatus.PLANNING
        state.budget.iterations_used += 1
        iteration = state.budget.iterations_used
        missing_angles = state.critique.missing_angles if state.critique else []

        resp = self.llm.generate(
            f"Create a structured JSON research plan for: {state.query}",
            system="You are a principal research planner. Return JSON only.",
            json_mode=True,
            metadata={
                "role": "planner",
                "query": state.query,
                "iteration": iteration,
                "max_subtasks": self.config.max_subtasks_per_plan,
                "missing_angles": missing_angles,
            },
        )
        state.budget.add_usage(resp.input_tokens, resp.output_tokens, resp.cost_usd)
        data = json.loads(resp.text)
        subtasks = [
            SubTask(
                question=t["question"],
                search_query=t["search_query"],
                rationale=t.get("rationale", ""),
                priority=int(t.get("priority", 2)),
            )
            for t in data.get("subtasks", [])[: self.config.max_subtasks_per_plan]
        ]
        risk_level = str(data.get("risk_level", "low"))
        requires_approval = self.config.require_approval_always or (
            self.config.require_approval_for_high_risk and risk_level == "high"
        )
        state.plan = ResearchPlan(
            objective=str(data.get("objective", state.query)),
            subtasks=subtasks,
            risk_level=risk_level,
            requires_human_approval=requires_approval,
            estimated_tool_calls=len(subtasks),
            iteration=iteration,
        )
        elapsed = (time.perf_counter() - start) * 1000
        self._record_event(
            state,
            "plan",
            "ok",
            elapsed,
            f"Planned {len(subtasks)} subtasks (iteration {iteration}, risk={risk_level}).",
        )
        return "hitl_gate"

    def _node_hitl_gate(self, state: ResearchState) -> str:
        start = time.perf_counter()
        if state.plan and state.plan.requires_human_approval and not state.approved:
            state.status = WorkflowStatus.AWAITING_APPROVAL
            elapsed = (time.perf_counter() - start) * 1000
            self._record_event(
                state,
                "hitl_gate",
                "paused",
                elapsed,
                f"Paused awaiting human approval (risk={state.plan.risk_level}).",
            )
            return "research"
        elapsed = (time.perf_counter() - start) * 1000
        self._record_event(state, "hitl_gate", "passed", elapsed, "Auto-approved plan execution.")
        return "research"

    def _execute_subtask(self, subtask: SubTask) -> tuple[SubTask, list[EvidenceItem], str | None]:
        try:
            raw_results = self.tools.execute(
                "web_search",
                query=subtask.search_query,
                max_results=self.config.max_results_per_task,
            )
            items: list[EvidenceItem] = []
            for entry in raw_results or []:
                snippet = str(entry.get("content", ""))
                allowed, clean_snippet, _ = self._apply_guardrail(
                    "tool_output",
                    snippet,
                    {"tool": "web_search", "url": entry.get("url", "")},
                )
                if not allowed:
                    continue
                items.append(
                    EvidenceItem(
                        subtask_id=subtask.id,
                        source_title=str(entry.get("title", "Untitled Source")),
                        source_url=str(entry.get("url", "")),
                        snippet=clean_snippet,
                        relevance_score=float(entry.get("relevance_score", 0.5)),
                        reliability_score=float(entry.get("reliability", 0.75)),
                        metadata={"domain": entry.get("domain", "")},
                    )
                )
            subtask.status = "completed"
            subtask.evidence_ids = [item.id for item in items]
            return subtask, items, None
        except Exception as exc:  # noqa: BLE001
            subtask.status = "failed"
            subtask.error = str(exc)
            return subtask, [], str(exc)

    def _node_research(self, state: ResearchState) -> str:
        start = time.perf_counter()
        state.status = WorkflowStatus.RESEARCHING
        assert state.plan is not None
        pending = [t for t in state.plan.subtasks if t.status == "pending"]
        existing_urls_per_task = {(e.subtask_id, e.source_url) for e in state.evidence}

        new_count = 0
        workers = min(self.config.max_workers, max(1, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._execute_subtask, t) for t in pending]
            for fut in as_completed(futures):
                _, items, _ = fut.result()
                state.budget.tool_calls_used += 1
                for item in items:
                    if (item.subtask_id, item.source_url) not in existing_urls_per_task:
                        state.evidence.append(item)
                        existing_urls_per_task.add((item.subtask_id, item.source_url))
                        new_count += 1

        elapsed = (time.perf_counter() - start) * 1000
        self._record_event(
            state,
            "research",
            "ok",
            elapsed,
            f"Executed {len(pending)} subtasks in parallel; collected {new_count} evidence items.",
        )
        return "verify"

    def _node_verify(self, state: ResearchState) -> str:
        start = time.perf_counter()
        state.status = WorkflowStatus.VERIFYING
        verified_ids: list[str] = []
        flagged_ids: list[str] = []
        domains: set[str] = set()
        reliabilities: list[float] = []

        # Deduplicate URLs globally for scoring while preserving per-subtask provenance.
        unique_urls: set[str] = set()
        for item in state.evidence:
            unique_urls.add(item.source_url)
            domain = item.metadata.get("domain") or urlparse(item.source_url).netloc
            if domain:
                domains.add(domain)
            reliabilities.append(item.reliability_score)
            if item.reliability_score >= 0.70 and len(item.snippet.strip()) >= 20:
                verified_ids.append(item.id)
            else:
                flagged_ids.append(item.id)

        diversity = min(1.0, len(domains) / 5.0)
        avg_rel = sum(reliabilities) / max(1, len(reliabilities))
        notes = [f"Unique URLs: {len(unique_urls)}, unique domains: {len(domains)}."]
        state.verification = VerificationReport(
            total_evidence=len(state.evidence),
            verified_evidence_ids=verified_ids,
            flagged_evidence_ids=flagged_ids,
            source_diversity_score=round(diversity, 3),
            average_reliability=round(avg_rel, 3),
            notes=notes,
        )
        elapsed = (time.perf_counter() - start) * 1000
        self._record_event(
            state,
            "verify",
            "ok",
            elapsed,
            f"Verified {len(verified_ids)}/{len(state.evidence)} items (diversity={diversity:.2f}).",
        )
        return "critique"

    def _node_critique(self, state: ResearchState) -> str:
        start = time.perf_counter()
        state.status = WorkflowStatus.CRITIQUING
        assert state.verification is not None
        resp = self.llm.generate(
            f"Evaluate evidence quality for query: {state.query}",
            system="You are a strict research critic. Return JSON only.",
            json_mode=True,
            metadata={
                "role": "critic",
                "evidence_count": len(state.evidence),
                "diversity": state.verification.source_diversity_score,
                "avg_reliability": state.verification.average_reliability,
                "iteration": state.budget.iterations_used,
                "max_iterations": state.budget.max_iterations,
                "min_quality": self.config.min_quality_score,
            },
        )
        state.budget.add_usage(resp.input_tokens, resp.output_tokens, resp.cost_usd)
        data = json.loads(resp.text)
        verdict = CritiqueVerdict(**data)
        state.critique = verdict
        should_replan = (
            not verdict.passed
            and verdict.recommended_action == "replan"
            and state.budget.iterations_used < state.budget.max_iterations
        )
        elapsed = (time.perf_counter() - start) * 1000
        self._record_event(
            state,
            "critique",
            "replan" if should_replan else "pass",
            elapsed,
            f"Quality={verdict.quality_score:.2f}, next={'plan' if should_replan else 'synthesize'}.",
        )
        return "plan" if should_replan else "synthesize"

    def _node_synthesize(self, state: ResearchState) -> str:
        start = time.perf_counter()
        state.status = WorkflowStatus.SYNTHESIZING
        # Build deduplicated citation table.
        citations: list[Citation] = []
        seen_urls: set[str] = set()
        for item in state.evidence:
            if item.source_url in seen_urls:
                continue
            seen_urls.add(item.source_url)
            citations.append(
                Citation(
                    index=len(citations) + 1,
                    evidence_id=item.id,
                    title=item.source_title,
                    url=item.source_url,
                    excerpt=item.snippet[:160],
                )
            )
        state.citations = citations

        resp = self.llm.generate(
            f"Synthesize a cited Markdown research brief for: {state.query}",
            system="You are an expert technical writer. Cite every factual claim using [n].",
            metadata={
                "role": "synthesizer",
                "query": state.query,
                "citations": [c.model_dump() for c in citations],
                "evidence": [e.model_dump() for e in state.evidence],
                "verification": state.verification.model_dump() if state.verification else {},
                "critique": state.critique.model_dump() if state.critique else {},
                "memory_hits": state.memory_hits,
            },
        )
        state.budget.add_usage(resp.input_tokens, resp.output_tokens, resp.cost_usd)

        allowed, clean_report, reason = self._apply_guardrail(
            "output", resp.text, {"thread_id": state.thread_id}
        )
        if not allowed:
            raise PermissionError(f"Final report blocked by output guardrail: {reason}")
        state.draft_report = clean_report
        state.status = WorkflowStatus.COMPLETED

        if self.config.save_to_memory and state.draft_report:
            self.memory.store(
                f"{state.query}: {state.draft_report[:400]}",
                source_thread_id=state.thread_id,
                metadata={"citations": len(state.citations)},
            )

        elapsed = (time.perf_counter() - start) * 1000
        self._record_event(
            state,
            "synthesize",
            "completed",
            elapsed,
            f"Synthesized {len(state.draft_report)} chars with {len(citations)} citations.",
        )
        return None  # type: ignore[return-value]
