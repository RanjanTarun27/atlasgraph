# AtlasGraph — Stateful Multi-Agent Research & Synthesis Platform

**AtlasGraph** is a production-grade agentic AI orchestration engine implementing bounded multi-agent workflows, durable SQLite checkpointing, human-in-the-loop (HITL) approval interrupts, time-travel checkpoint replay, hybrid semantic memory, and a native **LangGraph `StateGraph`** adapter.

## Architecture

```mermaid
flowchart TD
    A["Input Query"] --> B["Memory Recall + Input Guardrail"]
    B --> C["Planner Agent (Structured JSON)"]
    C --> D{"HITL Risk Gate"}
    D -- "High Risk" --> E["Pause & Checkpoint Interrupt"]
    E -- "Human Approve" --> F["Parallel Researcher Fan-Out"]
    D -- "Low/Medium Risk" --> F
    F --> G["Verifier (Source Diversity & Reliability)"]
    G --> H["Critic Quality Gate"]
    H -- "Below Threshold & Budget Left" --> C
    H -- "Passed" --> I["Synthesizer + Inline Citations"]
    I --> J["Memory Persist & Markdown Audit Report"]
```

## Key Industry Features

- **Bounded Stateful Graph Runtime** (`orchestrator.py`): Replaces brittle ReAct loops with explicit state transitions, hard iteration/tool/token/cost budgets, and structured event hooks.
- **Durable SQLite Checkpointing & Time-Travel Replay** (`checkpoint.py`): WAL-backed per-node state snapshots, thread history inspection, field-level state diffs, and thread forking from any historical checkpoint.
- **Human-in-the-Loop (HITL) Interrupts**: Automatically pauses high-risk plans (e.g., production deploys, credential operations, destructive actions) and resumes cleanly on approve/reject with reviewer feedback.
- **Parallel Tool Execution with Fault Tolerance** (`tools.py`): `ThreadPoolExecutor` fan-out/fan-in backed by a `ToolRegistry` with exponential backoff retries and per-tool circuit breakers.
- **Semantic Memory with TTL & Provenance** (`memory.py`): Persistent SQLite vector store using deterministic feature-hashing embeddings, cosine similarity retrieval, and automatic TTL expiration.
- **Provider-Agnostic LLM Layer** (`llm.py`): Supports OpenAI, Anthropic, and a deterministic zero-key `LocalHeuristicProvider` for offline development and CI.
- **Native LangGraph Adapter** (`langgraph_adapter.py`): Optional drop-in `StateGraph` + `SqliteSaver` implementation.
- **Security Guardrail Hook**: First-class hook point at `input`, `tool_output`, and `output` stages for seamless integration with **AegisAI**.

## Quickstart

```bash
pip install -e ".[dev]"

# Run a stateful research workflow (works offline with zero API keys!)
atlasgraph run "Production agentic AI security and observability" --thread-id demo-1

# Trigger HITL pause and resume
atlasgraph run "Plan a safe production deploy and delete database migration" --thread-id hr-1
atlasgraph resume hr-1 --approve --feedback "SRE approved"

# Inspect checkpoints & time-travel replay
atlasgraph history demo-1
atlasgraph replay <checkpoint_id> --fork-thread-id demo-fork

# Run tests
pytest -v
```

### Optional Live Backends

Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` (and install `.[openai]` or `.[anthropic]`) to use live frontier models, or install `.[langgraph]` to run the native LangGraph `StateGraph` adapter.

## License

MIT
