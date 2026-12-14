"""Protocol adapter translating between Claude Code and Antigravity hook payloads."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CLAUDE_SHELL_TOOLS = {"Bash"}
ANTIGRAVITY_SHELL_TOOLS = {"run_command"}

CLAUDE_WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
ANTIGRAVITY_WRITE_TOOLS = {"write_file", "edit_file"}

_MAJOR_MINOR_RE = re.compile(r"^(\d+)(?:\.(\d+))?")


def parse_major_minor(version_str: str | None) -> tuple[int, int] | None:
    """Parse leading major.minor integers, tolerating PEP 440 pre/post/local suffixes."""
    if not version_str:
        return None
    match = _MAJOR_MINOR_RE.match(version_str.strip())
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else 0
    return major, minor


@dataclass(frozen=True)
class NormalizedEvent:
    """Harness-independent representation of a lifecycle hook invocation."""

    harness: str
    event_name: str
    session_id: str
    cwd: str
    tool_kind: str
    tool_name: str
    command: str
    file_path: str
    tool_error: str
    tool_output: str
    continuation_active: bool
    termination_reason: str
    raw: dict[str, Any]


def detect_harness(payload: dict[str, Any]) -> str:
    """Infer whether stdin came from Antigravity (camelCase) or Claude Code."""
    if (
        "conversationId" in payload
        or "toolCall" in payload
        or "workspacePaths" in payload
        or "continuationActive" in payload
    ):
        return "antigravity"
    return "claude"


def _extract_tool_output(payload: dict[str, Any]) -> str:
    for key in ("tool_response", "tool_result", "toolOutput", "output"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            parts = [
                str(v)
                for k, v in value.items()
                if k in ("stdout", "stderr", "output", "content", "text") and v
            ]
            if parts:
                return "\n".join(parts)
            return json.dumps(value)
    return ""


def normalize_event(
    payload: dict[str, Any], default_event: str = ""
) -> NormalizedEvent:
    """Normalize a raw Claude Code or Antigravity stdin JSON payload."""
    harness = detect_harness(payload)

    if harness == "antigravity":
        event_name = str(payload.get("hookEventName") or default_event)
        session_id = str(payload.get("conversationId") or "default")
        workspace_paths = payload.get("workspacePaths") or []
        cwd = str(
            payload.get("cwd")
            or (workspace_paths[0] if workspace_paths else os.getcwd())
        )
        tool_call = payload.get("toolCall") or {}
        tool_name = str(tool_call.get("name") or "")
        args = tool_call.get("args") or {}
        if tool_name in ANTIGRAVITY_SHELL_TOOLS:
            tool_kind = "shell"
            command = str(args.get("CommandLine") or args.get("command") or "")
            file_path = ""
        elif tool_name in ANTIGRAVITY_WRITE_TOOLS:
            tool_kind = "file_write"
            command = ""
            file_path = str(args.get("Path") or args.get("path") or "")
        elif tool_name:
            tool_kind = "other"
            command = ""
            file_path = ""
        else:
            tool_kind = ""
            command = ""
            file_path = ""
        tool_error = str(payload.get("error") or "")
        tool_output = _extract_tool_output(payload)
        continuation_active = bool(payload.get("continuationActive", False))
        termination_reason = str(payload.get("terminationReason") or "")
    else:
        event_name = str(payload.get("hook_event_name") or default_event)
        session_id = str(payload.get("session_id") or "default")
        cwd = str(payload.get("cwd") or os.getcwd())
        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input") or {}
        if tool_name in CLAUDE_SHELL_TOOLS:
            tool_kind = "shell"
            command = str(tool_input.get("command") or "")
            file_path = ""
        elif tool_name in CLAUDE_WRITE_TOOLS:
            tool_kind = "file_write"
            command = ""
            file_path = str(
                tool_input.get("file_path")
                or tool_input.get("notebook_path")
                or tool_input.get("path")
                or ""
            )
        elif tool_name:
            tool_kind = "other"
            command = ""
            file_path = ""
        else:
            tool_kind = ""
            command = ""
            file_path = ""
        tool_error = str(payload.get("error") or "")
        tool_output = _extract_tool_output(payload)
        continuation_active = bool(payload.get("stop_hook_active", False))
        termination_reason = str(payload.get("termination_reason") or "NO_TOOL_CALL")

    return NormalizedEvent(
        harness=harness,
        event_name=event_name,
        session_id=session_id,
        cwd=cwd,
        tool_kind=tool_kind,
        tool_name=tool_name,
        command=command,
        file_path=file_path,
        tool_error=tool_error,
        tool_output=tool_output,
        continuation_active=continuation_active,
        termination_reason=termination_reason,
        raw=payload,
    )


class SessionStateStore:
    """Per-session JSON state persisted in PLUGIN_DATA or a temp directory."""

    def __init__(self, session_id: str, base_dir: Path | None = None) -> None:
        root = base_dir or self._default_dir()
        root.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", session_id)[:120] or "default"
        self.path = root / f"session_{safe_id}.json"

    @staticmethod
    def _default_dir() -> Path:
        env_dir = (
            os.environ.get("PYMC_HOOK_STATE_DIR")
            or os.environ.get("CLAUDE_PLUGIN_DATA")
            or os.environ.get("PLUGIN_DATA")
        )
        if env_dir:
            return Path(env_dir) / "pymc-hooks-state"
        return Path(tempfile.gettempdir()) / "pymc-plugin-hooks"

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def save(self, state: dict[str, Any]) -> None:
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(state, indent=2, sort_keys=True), encoding="utf-8"
            )
            tmp.replace(self.path)
        except OSError:
            pass


def format_session_start(harness: str, message: str) -> dict[str, Any]:
    if not message:
        return {}
    if harness == "antigravity":
        return {"injectSteps": [{"systemMessage": {"systemMessage": message}}]}
    return {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": message,
        }
    }


def format_pre_tool_use(
    harness: str, decision: str, reason: str = ""
) -> dict[str, Any]:
    if harness == "antigravity":
        out: dict[str, Any] = {"decision": decision}
        if reason:
            out["reason"] = reason
        return out
    hook_output: dict[str, Any] = {
        "hookEventName": "PreToolUse",
        "permissionDecision": decision,
    }
    if reason:
        hook_output["permissionDecisionReason"] = reason
    return {"hookSpecificOutput": hook_output}


def format_pre_tool_passthrough(harness: str) -> dict[str, Any]:
    """Return a non-blocking PreToolUse response for unflagged commands."""
    if harness == "antigravity":
        return {"decision": "allow"}
    return {}


def format_post_tool_use(
    harness: str,
    advisory: str,
    store: SessionStateStore,
    state: dict[str, Any],
) -> dict[str, Any]:
    if not advisory:
        return {}
    if harness == "antigravity":
        pending = list(state.get("pending_advisories") or [])
        if advisory not in pending:
            pending.append(advisory)
        state["pending_advisories"] = pending[-5:]
        store.save(state)
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": advisory,
        }
    }


def format_post_invocation(
    harness: str,
    store: SessionStateStore,
    state: dict[str, Any],
) -> dict[str, Any]:
    pending = list(state.get("pending_advisories") or [])
    if not pending:
        return {}
    state["pending_advisories"] = []
    store.save(state)
    combined = "\n\n".join(pending)
    if harness == "antigravity":
        return {
            "injectSteps": [{"systemMessage": {"systemMessage": combined}}],
            "terminationBehavior": "",
        }
    return {}


def format_stop(harness: str, should_block: bool, reason: str = "") -> dict[str, Any]:
    if not should_block:
        return {}
    if harness == "antigravity":
        return {"decision": "continue", "reason": reason}
    return {"decision": "block", "reason": reason}
