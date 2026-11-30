"""Unit and subprocess contract tests for dual-harness PyMC lifecycle hooks."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "shared"))

from pymc_hooks.code_guard import (  # noqa: E402
    analyze_python_source,
    check_shell_env_mutation,
)
from pymc_hooks.env_probe import (  # noqa: E402
    build_compatibility_notes,
    probe_environment,
)

CORE_CLI = (
    REPO_ROOT / "plugins" / "pymc-core" / "hooks" / "scripts" / "pymc_hook_cli.py"
)
MARKETING_CLI = (
    REPO_ROOT
    / "plugins"
    / "pymc-marketing"
    / "hooks"
    / "scripts"
    / "pymc_hook_cli.py"
)


def _run_hook(
    cli_path: Path,
    action: str,
    payload: dict,
    *,
    state_dir: Path,
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, dict]:
    env = os.environ.copy()
    env["PYMC_HOOK_STATE_DIR"] = str(state_dir)
    if extra_env:
        env.update(extra_env)
    cmd = [sys.executable, str(cli_path), action, *(extra_args or [])]
    proc = subprocess.run(
        cmd,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=False,
    )
    return proc.returncode, json.loads(proc.stdout)


class TestAstAndCompatibilityRules(unittest.TestCase):
    def test_probe_environment_runs_against_current_interpreter(self) -> None:
        exe, versions = probe_environment(str(REPO_ROOT))
        self.assertIsNotNone(exe)
        self.assertIn("python", versions)
        self.assertTrue(versions["python"])
        if exe and Path(exe).resolve() == Path(sys.executable).resolve():
            self.assertEqual(versions["python"], platform.python_version())

    def test_compatibility_notes_detect_api_eras_and_skew(self) -> None:
        notes = build_compatibility_notes(
            {
                "pymc": "6.4.0",
                "arviz": "1.3.0",
                "pymc-marketing": "1.2.0",
                "nutpie": "0.14.0",
            }
        )
        self.assertEqual(
            set(notes),
            {
                "arviz_datatree",
                "pymc_marketing_pin_skew",
                "nutpie_available",
                "h5netcdf_missing",
            },
        )

        legacy_notes = build_compatibility_notes({"pymc": "5.16.0", "arviz": "0.20.0"})
        self.assertEqual(
            set(legacy_notes),
            {"arviz_legacy", "pymc_legacy", "h5netcdf_missing"},
        )

    def test_shell_env_mutation_detector(self) -> None:
        self.assertIsNotNone(check_shell_env_mutation("pip install pymc==6.3.2"))
        self.assertIsNotNone(check_shell_env_mutation("uv add pymc-marketing"))
        self.assertIsNotNone(check_shell_env_mutation("pixi add arviz"))
        self.assertIsNone(check_shell_env_mutation("pytest tests/"))
        self.assertIsNone(check_shell_env_mutation("pip install requests"))

    def test_ast_flags_pymc_pitfalls(self) -> None:
        bad_code = """
import pymc as pm
import pymc_experimental as pmx

prior = pm.find_constrained_prior(pm.Gamma, lower=1, upper=5, init_guess={})
with pm.Model(coords={"group": ["a", "b"]}) as model:
    mu = pm.Normal("mu", 0, 1, dims="unknown_dim")
    idata = pm.sample(draws=100)
x = idata.posterior
"""
        findings = analyze_python_source(bad_code, env_versions={"arviz": "1.3.0"})
        ids = {f.rule_id for f in findings}
        self.assertEqual(ids, {"PYMC001", "PYMC002", "PYMC003", "PYMC004", "ARVIZ001"})

    def test_ast_flags_marketing_pitfalls(self) -> None:
        code = """
import pymc_marketing.mlflow as pmm_mlflow
pmm_mlflow.autolog()
preds = pyfunc_model.predict(df, original_scale=True)
"""
        findings = analyze_python_source(
            code,
            env_versions={"pymc-marketing": "1.2.0"},
            enable_marketing=True,
        )
        ids = {f.rule_id for f in findings}
        self.assertEqual(ids, {"PMM001", "PMM002"})

    def test_ast_clean_pymc6_code_has_zero_findings(self) -> None:
        clean_code = """
import pymc as pm
import numpy as np

with pm.Model(coords={"obs": np.arange(5)}) as model:
    x = pm.Normal("x", 0, 1, dims="obs")
    idata = pm.sample(draws=100, tune=100, chains=2, random_seed=42)
post = idata["posterior"]
"""
        self.assertEqual(
            analyze_python_source(clean_code, env_versions={"arviz": "1.3.0"}),
            [],
        )

    def test_ast_ignores_non_pymc_files(self) -> None:
        non_pymc = "import json\nprint(json.dumps({'a': 1}))\n"
        self.assertEqual(analyze_python_source(non_pymc), [])

    def test_ast_reports_syntax_error(self) -> None:
        findings = analyze_python_source("def broken(:\n    pass\n")
        self.assertEqual([f.rule_id for f in findings], ["SYNTAX001"])


class TestDualHarnessSubprocessContracts(unittest.TestCase):
    def test_pre_tool_use_claude_and_antigravity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            # Claude Code format: flagged install asks, benign passes through as {}
            rc, cc_out = _run_hook(
                CORE_CLI,
                "pre-tool",
                {
                    "session_id": "cc-1",
                    "cwd": tmp,
                    "tool_name": "Bash",
                    "tool_input": {"command": "uv pip install pymc==6.4.0"},
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                cc_out["hookSpecificOutput"]["permissionDecision"], "ask"
            )

            rc, cc_safe = _run_hook(
                CORE_CLI,
                "pre-tool",
                {
                    "session_id": "cc-1",
                    "cwd": tmp,
                    "tool_name": "Bash",
                    "tool_input": {"command": "pytest tests/"},
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(cc_safe, {})

            # Antigravity format: flagged install force_asks, benign returns decision=allow
            rc, ag_out = _run_hook(
                CORE_CLI,
                "pre-tool",
                {
                    "conversationId": "ag-1",
                    "cwd": tmp,
                    "hookEventName": "PreToolUse",
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "pip install pymc-marketing"},
                    },
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ag_out["decision"], "force_ask")
            self.assertIn("reason", ag_out)

            rc, ag_safe = _run_hook(
                CORE_CLI,
                "pre-tool",
                {
                    "conversationId": "ag-1",
                    "cwd": tmp,
                    "hookEventName": "PreToolUse",
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "git status"},
                    },
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ag_safe, {"decision": "allow"})

    def test_claude_plugin_data_state_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env.pop("PYMC_HOOK_STATE_DIR", None)
            env.pop("PLUGIN_DATA", None)
            env["CLAUDE_PLUGIN_DATA"] = tmp
            proc = subprocess.run(
                [sys.executable, str(CORE_CLI), "post-tool"],
                input=json.dumps(
                    {
                        "session_id": "cc-data-dir",
                        "cwd": tmp,
                        "tool_name": "Bash",
                        "tool_input": {"command": "python3 fit_model.py"},
                    }
                ),
                capture_output=True,
                text=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0)
            state_file = Path(tmp) / "pymc-hooks-state" / "session_cc-data-dir.json"
            self.assertTrue(state_file.is_file())

    def test_post_tool_use_and_post_invocation_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            bad_py = Path(tmp) / "bad_model.py"
            bad_py.write_text(
                "import pymc as pm\n"
                "with pm.Model() as m:\n"
                "    x = pm.Normal('x', 0, 1)\n"
                "    idata = pm.sample()\n",
                encoding="utf-8",
            )

            # Claude Code returns additionalContext directly in PostToolUse
            rc, cc_out = _run_hook(
                CORE_CLI,
                "post-tool",
                {
                    "session_id": "cc-post",
                    "cwd": tmp,
                    "tool_name": "Write",
                    "tool_input": {"file_path": str(bad_py)},
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertIn(
                "PYMC003", cc_out["hookSpecificOutput"]["additionalContext"]
            )

            # Antigravity returns {} in PostToolUse and emits injectSteps in PostInvocation
            rc, ag_post = _run_hook(
                CORE_CLI,
                "post-tool",
                {
                    "conversationId": "ag-post",
                    "cwd": tmp,
                    "hookEventName": "PostToolUse",
                    "toolCall": {
                        "name": "write_file",
                        "args": {"Path": str(bad_py)},
                    },
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ag_post, {})

            rc, ag_inv = _run_hook(
                CORE_CLI,
                "post-invocation",
                {
                    "conversationId": "ag-post",
                    "cwd": tmp,
                    "hookEventName": "PostInvocation",
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            msg = ag_inv["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("PYMC003", msg)

            # Second PostInvocation is drained and returns {}
            rc, ag_inv2 = _run_hook(
                CORE_CLI,
                "post-invocation",
                {
                    "conversationId": "ag-post",
                    "cwd": tmp,
                    "hookEventName": "PostInvocation",
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ag_inv2, {})

    def test_workflow_stop_guard_and_loop_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            # Simulate an Antigravity fit command without diagnostics
            _run_hook(
                CORE_CLI,
                "post-tool",
                {
                    "conversationId": "ag-fit",
                    "cwd": tmp,
                    "hookEventName": "PostToolUse",
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "python3 fit_model.py"},
                    },
                },
                state_dir=state_dir,
            )

            # First Stop nudges once
            rc, stop1 = _run_hook(
                CORE_CLI,
                "stop",
                {
                    "conversationId": "ag-fit",
                    "cwd": tmp,
                    "hookEventName": "Stop",
                    "terminationReason": "NO_TOOL_CALL",
                    "continuationActive": False,
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(stop1["decision"], "continue")
            self.assertIn("arviz-diagnostics", stop1["reason"])

            # Second Stop does NOT loop even if continuationActive were False
            rc, stop2 = _run_hook(
                CORE_CLI,
                "stop",
                {
                    "conversationId": "ag-fit",
                    "cwd": tmp,
                    "hookEventName": "Stop",
                    "terminationReason": "NO_TOOL_CALL",
                    "continuationActive": False,
                },
                state_dir=state_dir,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(stop2, {})

            # Claude Code fit followed by diagnostic check allows immediate stop
            _run_hook(
                MARKETING_CLI,
                "post-tool",
                {
                    "session_id": "cc-fit",
                    "cwd": tmp,
                    "tool_name": "Bash",
                    "tool_input": {"command": "python3 -c 'mmm.fit(X, y)'"},
                },
                state_dir=state_dir,
                extra_args=["--marketing"],
            )
            _run_hook(
                MARKETING_CLI,
                "post-tool",
                {
                    "session_id": "cc-fit",
                    "cwd": tmp,
                    "tool_name": "Bash",
                    "tool_input": {"command": "python3 -c 'az.summary(idata)'"},
                },
                state_dir=state_dir,
                extra_args=["--marketing"],
            )
            rc, cc_stop = _run_hook(
                MARKETING_CLI,
                "stop",
                {
                    "session_id": "cc-fit",
                    "cwd": tmp,
                    "stop_hook_active": False,
                },
                state_dir=state_dir,
                extra_args=["--marketing"],
            )
            self.assertEqual(rc, 0)
            self.assertEqual(cc_stop, {})

    def test_fail_open_on_malformed_stdin(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(CORE_CLI), "pre-tool"],
            input="{not valid json",
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(proc.stdout), {})


if __name__ == "__main__":
    unittest.main()
