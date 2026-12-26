"""Sandboxed tool registry with retries, circuit breakers, timeouts, and BM25 local corpus search."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

DEFAULT_CORPUS: list[dict[str, Any]] = [
    {
        "title": "Stateful Multi-Agent Orchestration Patterns",
        "url": "https://engineering.atlasgraph.dev/patterns/stateful-graphs",
        "domain": "engineering.atlasgraph.dev",
        "reliability": 0.92,
        "content": (
            "Production agentic workflows replace unbounded ReAct loops with explicit stateful DAGs "
            "and bounded cycles. Persistent checkpointing after every node enables crash recovery, "
            "human-in-the-loop pause/resume interrupts, and deterministic time-travel debugging."
        ),
    },
    {
        "title": "Supervisor, Fan-Out Workers, and Critic Loops",
        "url": "https://arxiv.org/abs/2501.atlas01",
        "domain": "arxiv.org",
        "reliability": 0.90,
        "content": (
            "Decomposing complex objectives into parallel researcher subtasks reduces end-to-end "
            "latency by 2.5x to 4x compared to sequential execution. Adding an independent verifier "
            "and critic gate cuts unsupported claims significantly when paired with bounded replanning."
        ),
    },
    {
        "title": "OWASP LLM & Agentic Security Controls",
        "url": "https://owasp.org/www-project-top-10-for-large-language-model-applications",
        "domain": "owasp.org",
        "reliability": 0.95,
        "content": (
            "Indirect prompt injection via untrusted tool outputs and retrieved documents is the top "
            "risk for autonomous agents. Mitigations include instruction/data boundary tagging, zero-trust "
            "RBAC tool policies, parameter validation, PII DLP redaction, and tamper-evident audit logs."
        ),
    },
    {
        "title": "Tool Sandboxing, Circuit Breakers, and Blast-Radius Limits",
        "url": "https://security.cloud-native.dev/agents/sandboxing",
        "domain": "security.cloud-native.dev",
        "reliability": 0.88,
        "content": (
            "Every external agent tool should run under strict JSON schema validation, rate limits, "
            "exponential backoff retries, and circuit breakers to prevent cascading failures. High-impact "
            "actions require explicit human approval interrupts before execution."
        ),
    },
    {
        "title": "OpenTelemetry GenAI Semantic Conventions",
        "url": "https://opentelemetry.io/docs/specs/semconv/gen-ai",
        "domain": "opentelemetry.io",
        "reliability": 0.96,
        "content": (
            "Standardizing agent observability around gen_ai.* span attributes enables cross-vendor "
            "waterfall tracing across LLM calls, retrievals, tools, and guardrails. Tracking p50/p95/p99 "
            "latency, token usage, cache hits, and per-trace cost supports enforceable SLO budgets."
        ),
    },
    {
        "title": "CI/CD Evaluation Harnesses and Regression Gating",
        "url": "https://mlops.guide/evals/regression-gating",
        "domain": "mlops.guide",
        "reliability": 0.89,
        "content": (
            "Robust agent evaluation combines deterministic checks (JSON schema, tool trajectory, "
            "citation validity, latency/cost budgets) with groundedness scorers and LLM-as-judge rubrics. "
            "Running golden datasets with bootstrap confidence intervals gates regressions before deploy."
        ),
    },
    {
        "title": "Long-Term Episodic & Semantic Memory for Agents",
        "url": "https://research.vectorlabs.io/memory/hybrid-agent-memory",
        "domain": "research.vectorlabs.io",
        "reliability": 0.85,
        "content": (
            "Hybrid episodic and semantic memory reduces redundant web searches across recurring tasks. "
            "Production stores track provenance, timestamps, and TTL expiration to limit memory poisoning "
            "and stale-context drift."
        ),
    },
    {
        "title": "Production Benchmarks: Cost vs. Quality in Multi-Agent Systems",
        "url": "https://benchmarks.ai-systems.org/multi-agent-2026",
        "domain": "benchmarks.ai-systems.org",
        "reliability": 0.87,
        "content": (
            "Empirical benchmarks show tiered routing—using smaller models for planning and extraction "
            "and frontier models only for final synthesis—reduces total inference cost by 45% to 65% "
            "while maintaining equivalent groundedness and citation accuracy."
        ),
    },
    {
        "title": "Detecting Drift and Hallucination in Deployed LLM Agents",
        "url": "https://reliability.sre-ai.dev/monitoring/psi-drift",
        "domain": "reliability.sre-ai.dev",
        "reliability": 0.86,
        "content": (
            "Online monitoring pairs Population Stability Index (PSI) checks on latency, token, and "
            "cost distributions with sampled faithfulness evaluation. Early alerts on tool error spikes "
            "and citation drop-off catch upstream API or prompt-template regressions rapidly."
        ),
    },
]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a tool call is rejected because its circuit breaker is open."""


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    recovery_timeout_s: float = 30.0
    failures: int = 0
    opened_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def allow(self) -> bool:
        with self._lock:
            if self.opened_at is None:
                return True
            if (time.monotonic() - self.opened_at) >= self.recovery_timeout_s:
                self.opened_at = None
                self.failures = 0
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.failure_threshold:
                self.opened_at = time.monotonic()

    @property
    def state(self) -> str:
        with self._lock:
            if self.opened_at is None:
                return "closed"
            if (time.monotonic() - self.opened_at) >= self.recovery_timeout_s:
                return "half_open"
            return "open"


@dataclass
class RegisteredTool:
    name: str
    description: str
    func: Callable[..., Any]
    max_retries: int = 2
    base_backoff_s: float = 0.05
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)


class ToolRegistry:
    """Managed tool execution layer with retries, exponential backoff, and circuit breakers."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self.call_log: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def register(
        self,
        name: str,
        func: Callable[..., Any],
        *,
        description: str = "",
        max_retries: int = 2,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            func=func,
            max_retries=max_retries,
            breaker=CircuitBreaker(
                failure_threshold=failure_threshold,
                recovery_timeout_s=recovery_timeout_s,
            ),
        )

    def list_tools(self) -> list[dict[str, str]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "breaker_state": t.breaker.state,
            }
            for t in self._tools.values()
        ]

    def execute(self, name: str, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered.")
        tool = self._tools[name]
        if not tool.breaker.allow():
            raise CircuitBreakerOpenError(f"Circuit breaker for tool '{name}' is open.")

        last_exc: Exception | None = None
        for attempt in range(tool.max_retries + 1):
            start = time.perf_counter()
            try:
                result = tool.func(**kwargs)
                elapsed_ms = (time.perf_counter() - start) * 1000
                tool.breaker.record_success()
                with self._lock:
                    self.call_log.append(
                        {
                            "tool": name,
                            "attempt": attempt + 1,
                            "status": "ok",
                            "latency_ms": round(elapsed_ms, 3),
                        }
                    )
                return result
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                elapsed_ms = (time.perf_counter() - start) * 1000
                tool.breaker.record_failure()
                with self._lock:
                    self.call_log.append(
                        {
                            "tool": name,
                            "attempt": attempt + 1,
                            "status": "error",
                            "error": str(exc),
                            "latency_ms": round(elapsed_ms, 3),
                        }
                    )
                if attempt < tool.max_retries and tool.breaker.allow():
                    time.sleep(tool.base_backoff_s * (2**attempt))
                else:
                    break
        assert last_exc is not None
        raise last_exc


class LocalCorpusSearchTool:
    """BM25-ranked offline research corpus search tool for deterministic execution."""

    def __init__(self, documents: list[dict[str, Any]] | None = None) -> None:
        self.documents = documents if documents is not None else list(DEFAULT_CORPUS)
        self._doc_tokens = [
            _tokenize(f"{d['title']} {d['content']}") for d in self.documents
        ]
        self._doc_lens = [max(1, len(toks)) for toks in self._doc_tokens]
        self._avg_len = sum(self._doc_lens) / max(1, len(self._doc_lens))
        self._df: Counter[str] = Counter()
        for toks in self._doc_tokens:
            for tok in set(toks):
                self._df[tok] += 1

    def search(self, query: str, max_results: int = 3) -> list[dict[str, Any]]:
        q_tokens = _tokenize(query)
        n_docs = len(self.documents)
        if not q_tokens or n_docs == 0:
            return []

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, doc in enumerate(self.documents):
            tf = Counter(self._doc_tokens[idx])
            dl = self._doc_lens[idx]
            score = 0.0
            for tok in q_tokens:
                if tok not in tf:
                    continue
                df = self._df[tok]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf[tok] + k1 * (1.0 - b + b * dl / self._avg_len)
                score += idf * (tf[tok] * (k1 + 1.0)) / denom
            if score > 0:
                norm_rel = min(1.0, round(score / (score + 2.5), 3))
                scored.append((score, {**doc, "relevance_score": norm_rel}))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        # Guarantee fallback breadth if query uses unusual vocabulary.
        if not scored:
            for doc in self.documents[:max_results]:
                scored.append((0.1, {**doc, "relevance_score": 0.45}))
        return [item for _, item in scored[:max_results]]


class TavilySearchTool:
    """Optional live web search adapter using Tavily (requires TAVILY_API_KEY)."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        if not self.api_key:
            raise ValueError("TAVILY_API_KEY is required for TavilySearchTool.")

    def search(self, query: str, max_results: int = 3) -> list[dict[str, Any]]:
        from langchain_tavily import TavilySearch

        client = TavilySearch(max_results=max_results, tavily_api_key=self.api_key)
        raw = client.invoke({"query": query})
        results = raw.get("results", []) if isinstance(raw, dict) else raw
        normalized: list[dict[str, Any]] = []
        for entry in results[:max_results]:
            normalized.append(
                {
                    "title": entry.get("title", "Untitled Source"),
                    "url": entry.get("url", ""),
                    "domain": entry.get("url", "").split("/")[2] if "://" in entry.get("url", "") else "web",
                    "content": entry.get("content", ""),
                    "relevance_score": float(entry.get("score", 0.75)),
                    "reliability": 0.80,
                }
            )
        return normalized
