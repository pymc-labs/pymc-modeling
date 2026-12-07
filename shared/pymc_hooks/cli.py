"""Unified CLI entrypoint for PyMC plugin lifecycle hooks (Claude Code & Antigravity)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .adapter import (
    SessionStateStore,
    detect_harness,
    format_post_invocation,
    format_pre_tool_passthrough,
    normalize_event,
)
from .code_guard import run_post_tool_code_guard, run_pre_tool_guard
from .env_probe import run_env_probe
from .workflow_guard import record_workflow_activity, run_stop_guard

EVENT_MAP = {
    "env-probe": "SessionStart",
    "pre-tool": "PreToolUse",
    "post-tool": "PostToolUse",
    "post-invocation": "PostInvocation",
    "stop": "Stop",
}


def dispatch(
    action: str,
    payload: dict[str, Any],
    *,
    enable_marketing: bool = False,
) -> dict[str, Any]:
    event = normalize_event(payload, default_event=EVENT_MAP.get(action, ""))
    store = SessionStateStore(event.session_id)

    if action == "env-probe":
        return run_env_probe(event, store)
    if action == "pre-tool":
        return run_pre_tool_guard(event)
    if action == "post-tool":
        record_workflow_activity(event, store)
        return run_post_tool_code_guard(event, store, enable_marketing=enable_marketing)
    if action == "post-invocation":
        state = store.load()
        return format_post_invocation(event.harness, store, state)
    if action == "stop":
        return run_stop_guard(event, store)
    return {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PyMC plugin lifecycle hook runner")
    parser.add_argument("action", choices=sorted(EVENT_MAP))
    parser.add_argument(
        "--marketing",
        action="store_true",
        help="Enable PyMC-Marketing specific static checks",
    )
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {}
    try:
        raw_text = sys.stdin.read().strip()
        parsed = json.loads(raw_text) if raw_text else {}
        if isinstance(parsed, dict):
            payload = parsed
        result = dispatch(args.action, payload, enable_marketing=args.marketing)
    except Exception:
        # Fail-open so a hook never crashes or deadlocks an agent session.
        if args.action == "pre-tool":
            result = format_pre_tool_passthrough(detect_harness(payload))
        else:
            result = {}

    sys.stdout.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
