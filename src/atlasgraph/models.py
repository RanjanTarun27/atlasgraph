"""Strict Pydantic v2 schemas for AtlasGraph stateful multi-agent workflows."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class WorkflowStatus(str, Enum):
    PENDING = "pending"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    RESEARCHING = "researching"
    VERIFYING = "verifying"
    CRITIQUING = "critiquing"
    SYNTHESIZING = "synthesizing"
    COMPLETED = "completed"
    FAILED = "failed"
    BUDGET_EXCEEDED = "budget_exceeded"


class SubTask(BaseModel):
    id: str = Field(default_factory=lambda: f"task_{uuid4().hex[:8]}")
    question: str
    search_query: str
    rationale: str = ""
    priority: int = Field(default=2, ge=1, le=5)
    status: str = "pending"  # pending | completed | failed | skipped
    error: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class ResearchPlan(BaseModel):
    objective: str
    subtasks: list[SubTask] = Field(default_factory=list)
    risk_level: str = "low"  # low | medium | high
    requires_human_approval: bool = False
    estimated_tool_calls: int = 0
    iteration: int = 1


class EvidenceItem(BaseModel):
    id: str = Field(default_factory=lambda: f"ev_{uuid4().hex[:8]}")
    subtask_id: str
    source_title: str
    source_url: str
    snippet: str
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    reliability_score: float = Field(default=0.75, ge=0.0, le=1.0)
    retrieved_at: str = Field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    index: int
    evidence_id: str
    title: str
    url: str
    excerpt: str


class VerificationReport(BaseModel):
    total_evidence: int = 0
    verified_evidence_ids: list[str] = Field(default_factory=list)
    flagged_evidence_ids: list[str] = Field(default_factory=list)
    source_diversity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    average_reliability: float = Field(default=0.0, ge=0.0, le=1.0)
    contradictions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CritiqueVerdict(BaseModel):
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    coverage_score: float = Field(default=0.0, ge=0.0, le=1.0)
    passed: bool = False
    missing_angles: list[str] = Field(default_factory=list)
    feedback: str = ""
    recommended_action: str = "synthesize"  # synthesize | replan


class InterruptRequest(BaseModel):
    interrupt_id: str = Field(default_factory=lambda: f"intr_{uuid4().hex[:8]}")
    thread_id: str
    checkpoint_id: str
    reason: str
    stage: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class BudgetTracker(BaseModel):
    max_iterations: int = 3
    max_tool_calls: int = 20
    max_tokens: int = 50_000
    max_cost_usd: float = 1.00
    iterations_used: int = 0
    tool_calls_used: int = 0
    input_tokens_used: int = 0
    output_tokens_used: int = 0
    cost_usd_used: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens_used + self.output_tokens_used

    def add_usage(self, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        self.input_tokens_used += max(0, input_tokens)
        self.output_tokens_used += max(0, output_tokens)
        self.cost_usd_used = round(self.cost_usd_used + max(0.0, cost_usd), 6)

    def check_exceeded(self) -> str | None:
        if self.tool_calls_used > self.max_tool_calls:
            return f"Tool call budget exceeded ({self.tool_calls_used}/{self.max_tool_calls})"
        if self.total_tokens > self.max_tokens:
            return f"Token budget exceeded ({self.total_tokens}/{self.max_tokens})"
        if self.cost_usd_used > self.max_cost_usd:
            return f"Cost budget exceeded (${self.cost_usd_used:.4f}/${self.max_cost_usd:.4f})"
        return None


class RunConfig(BaseModel):
    max_iterations: int = Field(default=2, ge=1, le=6)
    max_subtasks_per_plan: int = Field(default=4, ge=1, le=10)
    max_results_per_task: int = Field(default=3, ge=1, le=10)
    min_quality_score: float = Field(default=0.65, ge=0.0, le=1.0)
    max_workers: int = Field(default=4, ge=1, le=16)
    max_tool_calls: int = Field(default=24, ge=1, le=200)
    max_tokens: int = Field(default=60_000, ge=500, le=2_000_000)
    max_cost_usd: float = Field(default=1.50, ge=0.01, le=100.0)
    require_approval_for_high_risk: bool = True
    require_approval_always: bool = False
    use_memory: bool = True
    save_to_memory: bool = True


class NodeEvent(BaseModel):
    node: str
    status: str
    duration_ms: float = 0.0
    summary: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResearchState(BaseModel):
    thread_id: str = Field(default_factory=lambda: f"thr_{uuid4().hex[:10]}")
    query: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    current_node: str = "init"
    plan: ResearchPlan | None = None
    approved: bool = False
    approval_feedback: str | None = None
    memory_hits: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    verification: VerificationReport | None = None
    critique: CritiqueVerdict | None = None
    draft_report: str = ""
    citations: list[Citation] = Field(default_factory=list)
    budget: BudgetTracker = Field(default_factory=BudgetTracker)
    events: list[NodeEvent] = Field(default_factory=list)
    pending_interrupt: InterruptRequest | None = None
    error: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class CheckpointRecord(BaseModel):
    checkpoint_id: str
    thread_id: str
    parent_checkpoint_id: str | None = None
    step: int
    node: str
    status: str
    state_json: str
    created_at: str


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
