"""Native LangGraph StateGraph adapter with SqliteSaver checkpointing (optional extra: langgraph)."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, TypedDict

from atlasgraph.llm import LLMProvider, LocalHeuristicProvider
from atlasgraph.tools import LocalCorpusSearchTool


class GraphState(TypedDict, total=False):
    query: str
    subtasks: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    iteration: int
    quality_score: float
    report: str


def build_langgraph_workflow(
    *,
    llm: LLMProvider | None = None,
    search_tool: LocalCorpusSearchTool | None = None,
    checkpoint_db_path: str = ":memory:",
) -> Any:
    """Compile a native LangGraph StateGraph backed by SQLite checkpointing."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import END, START, StateGraph

    provider = llm or LocalHeuristicProvider()
    corpus = search_tool or LocalCorpusSearchTool()

    def planner(state: GraphState) -> GraphState:
        iteration = int(state.get("iteration", 0)) + 1
        resp = provider.generate(
            state["query"],
            json_mode=True,
            metadata={"role": "planner", "query": state["query"], "iteration": iteration, "max_subtasks": 3},
        )
        plan = json.loads(resp.text)
        return {"subtasks": plan.get("subtasks", []), "iteration": iteration}

    def researcher(state: GraphState) -> GraphState:
        evidence = list(state.get("evidence", []))
        seen = {e["source_url"] for e in evidence}
        for task in state.get("subtasks", []):
            for hit in corpus.search(task["search_query"], max_results=2):
                if hit["url"] not in seen:
                    seen.add(hit["url"])
                    evidence.append(
                        {
                            "source_title": hit["title"],
                            "source_url": hit["url"],
                            "snippet": hit["content"],
                            "reliability_score": hit["reliability"],
                        }
                    )
        return {"evidence": evidence}

    def critic(state: GraphState) -> GraphState:
        evidence = state.get("evidence", [])
        resp = provider.generate(
            state["query"],
            json_mode=True,
            metadata={
                "role": "critic",
                "evidence_count": len(evidence),
                "diversity": min(1.0, len(evidence) / 5.0),
                "avg_reliability": 0.90,
                "iteration": state.get("iteration", 1),
                "max_iterations": 2,
            },
        )
        verdict = json.loads(resp.text)
        return {"quality_score": float(verdict["quality_score"])}

    def route_after_critic(state: GraphState) -> str:
        if state.get("quality_score", 0.0) < 0.65 and state.get("iteration", 1) < 2:
            return "planner"
        return "synthesizer"

    def synthesizer(state: GraphState) -> GraphState:
        evidence = state.get("evidence", [])
        citations = [
            {"index": i, "title": e["source_title"], "url": e["source_url"], "excerpt": e["snippet"][:120]}
            for i, e in enumerate(evidence, start=1)
        ]
        resp = provider.generate(
            state["query"],
            metadata={
                "role": "synthesizer",
                "query": state["query"],
                "citations": citations,
                "evidence": evidence,
                "verification": {"average_reliability": 0.9, "source_diversity_score": min(1.0, len(evidence) / 5.0)},
                "critique": {"quality_score": state.get("quality_score", 0.0)},
            },
        )
        return {"report": resp.text}

    builder = StateGraph(GraphState)
    builder.add_node("planner", planner)
    builder.add_node("researcher", researcher)
    builder.add_node("critic", critic)
    builder.add_node("synthesizer", synthesizer)
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "critic")
    builder.add_conditional_edges("critic", route_after_critic, {"planner": "planner", "synthesizer": "synthesizer"})
    builder.add_edge("synthesizer", END)

    conn = sqlite3.connect(checkpoint_db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return builder.compile(checkpointer=checkpointer)
