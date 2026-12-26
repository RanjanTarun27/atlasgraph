"""Command-line interface for AtlasGraph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlasgraph.checkpoint import SQLiteCheckpointer
from atlasgraph.llm import build_default_provider
from atlasgraph.memory import SemanticMemoryStore
from atlasgraph.models import RunConfig
from atlasgraph.orchestrator import AtlasGraphOrchestrator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="atlasgraph",
        description="Stateful multi-agent research & synthesis platform.",
    )
    parser.add_argument("--db", default="atlasgraph.db", help="SQLite checkpoint DB path.")
    parser.add_argument("--memory-db", default="atlasgraph_memory.db", help="SQLite memory DB path.")
    parser.add_argument("--provider", default="auto", choices=["auto", "local", "openai", "anthropic"])
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a research workflow.")
    p_run.add_argument("query", help="Research question.")
    p_run.add_argument("--thread-id", default=None)
    p_run.add_argument("--output", default=None, help="Optional Markdown output path.")
    p_run.add_argument("--require-approval", action="store_true")

    p_resume = sub.add_parser("resume", help="Resume a paused HITL workflow.")
    p_resume.add_argument("thread_id")
    p_resume.add_argument("--approve", action="store_true")
    p_resume.add_argument("--reject", action="store_true")
    p_resume.add_argument("--feedback", default=None)

    p_hist = sub.add_parser("history", help="Show checkpoint history for a thread.")
    p_hist.add_argument("thread_id")

    p_replay = sub.add_parser("replay", help="Replay/fork execution from a checkpoint ID.")
    p_replay.add_argument("checkpoint_id")
    p_replay.add_argument("--fork-thread-id", default=None)

    p_diff = sub.add_parser("diff", help="Diff two checkpoints.")
    p_diff.add_argument("checkpoint_a")
    p_diff.add_argument("checkpoint_b")

    args = parser.parse_args(argv)
    cp = SQLiteCheckpointer(args.db)
    mem = SemanticMemoryStore(args.memory_db)

    try:
        if args.command == "history":
            for rec in cp.list_history(args.thread_id):
                print(f"Step {rec.step:02d} | {rec.checkpoint_id} | {rec.node:15s} | {rec.status}")
            return 0
        if args.command == "diff":
            print(json.dumps(cp.diff(args.checkpoint_a, args.checkpoint_b), indent=2))
            return 0

        orch = AtlasGraphOrchestrator(
            llm=build_default_provider(args.provider),
            checkpointer=cp,
            memory=mem,
            config=RunConfig(require_approval_always=getattr(args, "require_approval", False)),
        )
        if args.command == "run":
            state = orch.run(args.query, thread_id=args.thread_id)
        elif args.command == "resume":
            approved = bool(args.approve and not args.reject)
            state = orch.resume(args.thread_id, approved=approved, feedback=args.feedback)
        elif args.command == "replay":
            state = orch.replay(args.checkpoint_id, fork_thread_id=args.fork_thread_id)
        else:
            return 1

        print(f"Thread: {state.thread_id} | Status: {state.status.value}")
        if state.pending_interrupt:
            print(f"INTERRUPT: {state.pending_interrupt.reason}")
            print(f"Resume with: atlasgraph resume {state.thread_id} --approve")
            return 2
        if state.draft_report:
            if getattr(args, "output", None):
                Path(args.output).write_text(state.draft_report, encoding="utf-8")
                print(f"Saved report to {args.output}")
            else:
                print("\n" + state.draft_report)
        return 0 if state.status.value == "completed" else 1
    finally:
        cp.close()
        mem.close()


if __name__ == "__main__":
    raise SystemExit(main())
