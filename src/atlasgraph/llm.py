"""Provider-agnostic LLM layer with OpenAI, Anthropic, and deterministic local heuristic backends."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Protocol, runtime_checkable

from atlasgraph.models import LLMResponse

_HIGH_RISK_KEYWORDS = (
    "financial advice",
    "medical diagnosis",
    "legal opinion",
    "production deploy",
    "delete database",
    "exploit",
    "zero-day",
    "credentials",
    "password",
    "transfer funds",
)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@runtime_checkable
class LLMProvider(Protocol):
    model: str

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        json_mode: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


class LocalHeuristicProvider:
    """Deterministic zero-key provider for offline demos, CI, and integration tests."""

    def __init__(self, model: str = "atlas-local-heuristic-v1") -> None:
        self.model = model

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        json_mode: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        meta = metadata or {}
        role = str(meta.get("role", "general"))

        if role == "planner":
            query = str(meta.get("query", prompt))
            iteration = int(meta.get("iteration", 1))
            max_subtasks = int(meta.get("max_subtasks", 4))
            missing = meta.get("missing_angles", [])
            subtasks = self._plan_subtasks(query, iteration, max_subtasks, missing)
            lower_q = query.lower()
            is_high_risk = any(k in lower_q for k in _HIGH_RISK_KEYWORDS)
            payload = {
                "objective": f"Produce an evidence-backed technical analysis of: {query}",
                "risk_level": "high" if is_high_risk else ("medium" if len(subtasks) >= 4 else "low"),
                "subtasks": subtasks,
            }
            text = json.dumps(payload, indent=2)
        elif role == "critic":
            evidence_count = int(meta.get("evidence_count", 0))
            diversity = float(meta.get("diversity", 0.0))
            avg_rel = float(meta.get("avg_reliability", 0.0))
            iteration = int(meta.get("iteration", 1))
            max_iterations = int(meta.get("max_iterations", 2))
            coverage = min(1.0, evidence_count / 6.0)
            quality = round(0.45 * coverage + 0.30 * diversity + 0.25 * avg_rel, 3)
            min_quality = float(meta.get("min_quality", 0.65))
            passed = quality >= min_quality or iteration >= max_iterations
            missing_angles: list[str] = []
            if coverage < 0.8:
                missing_angles.append("benchmarks and empirical trade-offs")
            if diversity < 0.6:
                missing_angles.append("independent security and failure-mode perspectives")
            payload = {
                "quality_score": quality,
                "coverage_score": round(coverage, 3),
                "passed": passed,
                "missing_angles": missing_angles,
                "feedback": (
                    "Evidence set meets diversity and reliability thresholds."
                    if passed
                    else "Evidence coverage is thin; execute one targeted follow-up research cycle."
                ),
                "recommended_action": "synthesize" if passed else "replan",
            }
            text = json.dumps(payload, indent=2)
        elif role == "synthesizer":
            text = self._synthesize_report(meta)
        else:
            text = f"Processed prompt ({len(prompt)} chars) with {self.model}."

        elapsed_ms = (time.perf_counter() - start) * 1000
        in_tok = _approx_tokens(system + prompt)
        out_tok = _approx_tokens(text)
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=0.0,
            latency_ms=round(elapsed_ms, 3),
            metadata={"provider": "local", "role": role},
        )

    def _plan_subtasks(
        self,
        query: str,
        iteration: int,
        max_subtasks: int,
        missing_angles: list[str],
    ) -> list[dict[str, Any]]:
        clean_q = re.sub(r"\s+", " ", query).strip()
        if iteration > 1 and missing_angles:
            tasks = []
            for idx, angle in enumerate(missing_angles[:max_subtasks], start=1):
                tasks.append(
                    {
                        "question": f"What do authoritative sources report on {angle} for {clean_q}?",
                        "search_query": f"{clean_q} {angle}",
                        "rationale": f"Fill gap identified by critic (iteration {iteration}): {angle}.",
                        "priority": idx,
                    }
                )
            return tasks

        templates = [
            ("core architecture and key patterns", "architecture patterns design"),
            ("security risks and mitigations", "security prompt injection guardrails"),
            ("evaluation metrics and observability", "evaluation metrics tracing observability"),
            ("production trade-offs and best practices", "production benchmarks trade-offs"),
        ]
        tasks = []
        for idx, (label, keywords) in enumerate(templates[:max_subtasks], start=1):
            tasks.append(
                {
                    "question": f"What are the proven {label} for {clean_q}?",
                    "search_query": f"{clean_q} {keywords}",
                    "rationale": f"Cover {label} dimension for comprehensive synthesis.",
                    "priority": idx,
                }
            )
        return tasks

    def _synthesize_report(self, meta: dict[str, Any]) -> str:
        query = str(meta.get("query", "Research Topic"))
        citations = meta.get("citations", [])
        evidence = meta.get("evidence", [])
        verification = meta.get("verification") or {}
        critique = meta.get("critique") or {}
        memory_hits = meta.get("memory_hits", [])

        lines: list[str] = [
            f"# Research Brief: {query}",
            "",
            "## Executive Summary",
            (
                f"This report synthesizes **{len(evidence)}** evidence items across "
                f"**{len(citations)}** unique cited sources, achieving a verification "
                f"reliability score of **{verification.get('average_reliability', 0.0):.2f}** "
                f"and critic quality score of **{critique.get('quality_score', 0.0):.2f}**."
            ),
        ]

        if memory_hits:
            lines.extend(
                [
                    "",
                    "## Prior Institutional Memory",
                    f"Retrieved **{len(memory_hits)}** related prior findings to reduce redundant research.",
                ]
            )

        lines.extend(["", "## Key Findings"])
        if not evidence:
            lines.append("- No external evidence items were retrieved for this query.")
        else:
            seen_urls: dict[str, int] = {c["url"]: c["index"] for c in citations}
            for item in evidence[:8]:
                idx = seen_urls.get(item["source_url"], 1)
                snippet = item["snippet"].strip().replace("\n", " ")
                if len(snippet) > 260:
                    snippet = snippet[:257].rstrip() + "..."
                lines.append(f"- **{item['source_title']}**: {snippet} [{idx}]")

        contradictions = verification.get("contradictions") or []
        lines.extend(["", "## Verification & Risk Notes"])
        lines.append(
            f"- Source diversity score: **{verification.get('source_diversity_score', 0.0):.2f}**"
        )
        lines.append(
            f"- Flagged low-reliability items: **{len(verification.get('flagged_evidence_ids', []))}**"
        )
        if contradictions:
            for note in contradictions:
                lines.append(f"- Potential tension: {note}")
        else:
            lines.append("- No major contradictions detected across verified evidence.")

        lines.extend(
            [
                "",
                "## Operational Recommendations",
                "1. Enforce strict schema validation, bounded loop budgets, and durable checkpointing on every agent workflow.",
                "2. Wrap tool calls and retrieved content behind zero-trust policy checks and indirect-injection scanners.",
                "3. Track per-span latency, token cost, and golden-dataset regression scores continuously in CI/CD.",
                "",
                "## References",
            ]
        )
        for cite in citations:
            lines.append(f"[{cite['index']}] {cite['title']} — {cite['url']}")
        return "\n".join(lines)


class OpenAIProvider:
    """OpenAI Chat Completions adapter (optional dependency: openai)."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIProvider.")

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        json_mode: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.2}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        resp = client.chat.completions.create(**kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        in_tok = int(getattr(usage, "prompt_tokens", 0) or _approx_tokens(prompt))
        out_tok = int(getattr(usage, "completion_tokens", 0) or _approx_tokens(text))
        cost = round(in_tok * 0.15 / 1_000_000 + out_tok * 0.60 / 1_000_000, 6)
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_ms=round(elapsed_ms, 3),
            metadata={"provider": "openai", **(metadata or {})},
        )


class AnthropicProvider:
    """Anthropic Messages API adapter (optional dependency: anthropic)."""

    def __init__(self, model: str = "claude-3-5-sonnet-latest", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for AnthropicProvider.")

    def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        json_mode: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        from anthropic import Anthropic

        client = Anthropic(api_key=self.api_key)
        start = time.perf_counter()
        resp = client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=system or "You are a rigorous technical research assistant.",
            messages=[{"role": "user", "content": prompt}],
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
        in_tok = int(getattr(resp.usage, "input_tokens", 0) or _approx_tokens(prompt))
        out_tok = int(getattr(resp.usage, "output_tokens", 0) or _approx_tokens(text))
        cost = round(in_tok * 3.0 / 1_000_000 + out_tok * 15.0 / 1_000_000, 6)
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_ms=round(elapsed_ms, 3),
            metadata={"provider": "anthropic", **(metadata or {})},
        )


def build_default_provider(provider_name: str = "auto") -> LLMProvider:
    """Resolve provider from explicit name or environment variables, defaulting to offline heuristic."""
    choice = provider_name.lower().strip()
    if choice == "openai":
        return OpenAIProvider()
    if choice == "anthropic":
        return AnthropicProvider()
    if choice == "local":
        return LocalHeuristicProvider()
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIProvider()
    if os.getenv("ANTHROPIC_API_KEY"):
        return AnthropicProvider()
    return LocalHeuristicProvider()
