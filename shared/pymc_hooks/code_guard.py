"""PreToolUse env-protection gate and PostToolUse static AST/ruff checks for PyMC."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapter import (
    NormalizedEvent,
    SessionStateStore,
    format_post_tool_use,
    format_pre_tool_passthrough,
    format_pre_tool_use,
    parse_major_minor,
)

PROTECTED_PACKAGE_RE = re.compile(
    r"\b(?:pymc|pymc-extras|pymc-marketing|pytensor|arviz|arviz-stats|arviz-plots|bambi|causalpy|nutpie|preliz)\b",
    re.IGNORECASE,
)

INSTALL_COMMAND_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:(?:python3?|py)\s+-m\s+pip|pip3?|uv\s+pip|uv|conda|mamba|micromamba|pixi)\s+(?:install|add|upgrade|uninstall)\b",
    re.IGNORECASE,
)

PYMC_IMPORTS = {
    "pymc",
    "pytensor",
    "arviz",
    "arviz_stats",
    "arviz_plots",
    "pymc_extras",
    "pymc_experimental",
    "pymc_marketing",
    "bambi",
    "causalpy",
    "nutpie",
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    line: int
    message: str

    def render(self) -> str:
        return f"L{self.line} [{self.rule_id} {self.severity}]: {self.message}"


def check_shell_env_mutation(command: str) -> str | None:
    """Return a warning reason if a shell command installs/modifies PyMC packages."""
    if not command or os.environ.get("PYMC_HOOK_ALLOW_INSTALL") == "1":
        return None
    if INSTALL_COMMAND_RE.search(command) and PROTECTED_PACKAGE_RE.search(command):
        return (
            "Command modifies PyMC ecosystem packages in the environment. "
            "Confirm before installing, upgrading, or overriding dependency pins "
            "(set PYMC_HOOK_ALLOW_INSTALL=1 to silence)."
        )
    return None


def _collect_imports(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _extract_dict_str_keys(node: ast.AST) -> set[str] | None:
    """Return string keys of a literal dict, or None if keys are dynamic."""
    if not isinstance(node, ast.Dict):
        return None
    keys: set[str] = set()
    for k in node.keys:
        if isinstance(k, ast.Constant) and isinstance(k.value, str):
            keys.add(k.value)
        else:
            return None
    return keys


def _extract_dims_strings(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.append(elt.value)
        return out
    return []


def _call_attr_name(node: ast.Call) -> tuple[str | None, str | None]:
    func = node.func
    if isinstance(func, ast.Attribute):
        owner = func.value.id if isinstance(func.value, ast.Name) else None
        return owner, func.attr
    if isinstance(func, ast.Name):
        return None, func.id
    return None, None


def _is_arviz_v1_plus(env_versions: dict[str, str]) -> bool:
    arviz_mm = parse_major_minor(env_versions.get("arviz"))
    if arviz_mm is None:
        return True  # Default guidance assumes modern ArviZ 1.x DataTree
    return arviz_mm[0] >= 1


def analyze_python_source(
    source: str,
    *,
    env_versions: dict[str, str] | None = None,
    enable_marketing: bool = False,
) -> list[Finding]:
    """Run fast stdlib AST checks for high-signal PyMC/ArviZ/Marketing pitfalls."""
    env_versions = env_versions or {}
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [
            Finding(
                rule_id="SYNTAX001",
                severity="warning",
                line=exc.lineno or 1,
                message=f"Python syntax error: {exc.msg}",
            )
        ]

    imports = _collect_imports(tree)
    if not (imports & PYMC_IMPORTS):
        return []

    findings: list[Finding] = []
    check_marketing = enable_marketing or ("pymc_marketing" in imports)
    arviz_v1 = _is_arviz_v1_plus(env_versions)
    pymc_mm = parse_major_minor(env_versions.get("pymc"))
    pymc_v6_or_default = pymc_mm is None or pymc_mm >= (6, 0)
    pymc_v65_or_default = pymc_mm is None or pymc_mm >= (6, 5)

    has_autolog = False
    has_persistence = False
    autolog_line = 1

    # Track aliases for pymc (commonly pm) and pymc_marketing.mlflow
    pymc_aliases = {"pm", "pymc"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pymc":
                    pymc_aliases.add(alias.asname or "pymc")
                if alias.name == "pymc_experimental" or alias.name.startswith(
                    "pymc_experimental."
                ):
                    findings.append(
                        Finding(
                            rule_id="PYMC001",
                            severity="warning",
                            line=node.lineno,
                            message="`pymc_experimental` is deprecated; import from `pymc_extras` instead.",
                        )
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "pymc_experimental" or node.module.startswith(
                "pymc_experimental."
            ):
                findings.append(
                    Finding(
                        rule_id="PYMC001",
                        severity="warning",
                        line=node.lineno,
                        message="`pymc_experimental` is deprecated; import from `pymc_extras` instead.",
                    )
                )

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            owner, attr = _call_attr_name(node)
            kw_names = {kw.arg for kw in node.keywords if kw.arg}

            if attr == "find_constrained_prior" and (
                owner is None or owner in pymc_aliases
            ):
                findings.append(
                    Finding(
                        rule_id="PYMC002",
                        severity="warning",
                        line=node.lineno,
                        message="`pm.find_constrained_prior` is deprecated; prefer `preliz.maxent` or `preliz.quartile`.",
                    )
                )

            if attr == "sample" and owner in pymc_aliases:
                if "random_seed" not in kw_names:
                    findings.append(
                        Finding(
                            rule_id="PYMC003",
                            severity="info",
                            line=node.lineno,
                            message="`pm.sample()` called without `random_seed=`; specify a seed for reproducibility.",
                        )
                    )
                if "nuts_sampler_kwargs" in kw_names and pymc_v6_or_default:
                    findings.append(
                        Finding(
                            rule_id="PYMC005",
                            severity="warning",
                            line=node.lineno,
                            message="`pm.sample(..., nuts_sampler_kwargs=...)` is deprecated in PyMC 6+; pass `nuts={...}` instead.",
                        )
                    )

            if (
                attr in ("CholeskyCorrTransform", "CholeskyCorr")
                and ("upper" in kw_names or len(node.args) > 1)
                and pymc_v65_or_default
            ):
                findings.append(
                    Finding(
                        rule_id="PYMC006",
                        severity="warning",
                        line=node.lineno,
                        message="`CholeskyCorrTransform(upper=...)` was removed in PyMC 6.5.0; CholeskyCorrTransform always returns a lower-triangular factor.",
                    )
                )

            if check_marketing:
                if attr == "autolog":
                    has_autolog = True
                    autolog_line = node.lineno
                if attr in ("to_netcdf", "to_zarr", "log_inference_data", "save"):
                    has_persistence = True
                if attr == "predict" and "original_scale" in kw_names:
                    pmm_mm = parse_major_minor(env_versions.get("pymc-marketing"))
                    if pmm_mm is None or (1, 2) <= pmm_mm <= (1, 5):
                        findings.append(
                            Finding(
                                rule_id="PMM001",
                                severity="warning",
                                line=node.lineno,
                                message=(
                                    "PyMC-Marketing 1.2–1.5 MLflow pyfunc wrapper fails when forwarding `original_scale`; "
                                    "prefer native `MMM.load` restoration if calling a pyfunc model."
                                ),
                            )
                        )

        elif isinstance(node, ast.Attribute) and arviz_v1:
            if node.attr in (
                "posterior",
                "sample_stats",
                "prior",
                "prior_predictive",
                "posterior_predictive",
                "log_likelihood",
            ):
                owner_expr: str | None = None
                if isinstance(node.value, ast.Name) and node.value.id in (
                    "dt",
                    "idata",
                    "trace",
                    "prior_dt",
                    "posterior_dt",
                    "inference_dt",
                    "posterior_idata",
                ):
                    owner_expr = node.value.id
                elif (
                    isinstance(node.value, ast.Attribute) and node.value.attr == "idata"
                ):
                    owner_expr = (
                        f"{node.value.value.id}.idata"
                        if isinstance(node.value.value, ast.Name)
                        else "model.idata"
                    )
                if owner_expr is not None:
                    findings.append(
                        Finding(
                            rule_id="ARVIZ001",
                            severity="info",
                            line=node.lineno,
                            message=(
                                f'On ArviZ 1.x DataTree, prefer mapping access `{owner_expr}["{node.attr}"]` '
                                f"over attribute access `{owner_expr}.{node.attr}`."
                            ),
                        )
                    )

        elif isinstance(node, ast.With):
            _check_model_coords_dims(node, pymc_aliases, findings)

    if check_marketing and has_autolog and not has_persistence:
        findings.append(
            Finding(
                rule_id="PMM002",
                severity="info",
                line=autolog_line,
                message=(
                    "Generic `pymc_marketing.mlflow.autolog()` does not persist inference data; "
                    "explicitly call `dt.to_netcdf(...)`, `dt.to_zarr(...)`, or `log_inference_data(...)`."
                ),
            )
        )

    findings.sort(key=lambda f: (f.line, f.rule_id))
    return findings


def _check_model_coords_dims(
    with_node: ast.With,
    pymc_aliases: set[str],
    findings: list[Finding],
) -> None:
    """Flag literal dims= names that are absent from a literal pm.Model(coords={...})."""
    declared_coords: set[str] | None = None
    has_dynamic_add_coord = False

    for item in with_node.items:
        ctx = item.context_expr
        if isinstance(ctx, ast.Call):
            owner, attr = _call_attr_name(ctx)
            if attr == "Model" and (owner is None or owner in pymc_aliases):
                for kw in ctx.keywords:
                    if kw.arg == "coords":
                        declared_coords = _extract_dict_str_keys(kw.value)

    if declared_coords is None:
        return

    for sub in ast.walk(with_node):
        if isinstance(sub, ast.Call):
            _, attr = _call_attr_name(sub)
            if attr in ("add_coord", "add_coords"):
                has_dynamic_add_coord = True
                break

    if has_dynamic_add_coord:
        return

    for sub in ast.walk(with_node):
        if isinstance(sub, ast.Call):
            for kw in sub.keywords:
                if kw.arg == "dims":
                    for dim in _extract_dims_strings(kw.value):
                        if dim not in declared_coords:
                            findings.append(
                                Finding(
                                    rule_id="PYMC004",
                                    severity="warning",
                                    line=sub.lineno,
                                    message=(
                                        f'Dimension "{dim}" is not declared in enclosing `pm.Model(coords=...)` '
                                        f"({sorted(declared_coords)})."
                                    ),
                                )
                            )


def _run_ruff_check(file_path: Path, timeout: float = 2.0) -> str | None:
    ruff_bin = shutil.which("ruff")
    if not ruff_bin:
        return None
    try:
        proc = subprocess.run(
            [ruff_bin, "check", "--select", "E4,E7,E9,F", "--no-fix", str(file_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        return None
    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    return "\n".join(lines[:6]) if lines else None


def run_pre_tool_guard(event: NormalizedEvent) -> dict[str, Any]:
    if event.tool_kind != "shell":
        return format_pre_tool_passthrough(event.harness)
    reason = check_shell_env_mutation(event.command)
    if reason:
        decision = "force_ask" if event.harness == "antigravity" else "ask"
        return format_pre_tool_use(event.harness, decision, reason)
    return format_pre_tool_passthrough(event.harness)


def run_post_tool_code_guard(
    event: NormalizedEvent,
    store: SessionStateStore,
    *,
    enable_marketing: bool = False,
) -> dict[str, Any]:
    if event.tool_kind != "file_write" or not event.file_path:
        return {}
    path = Path(event.file_path)
    if not path.is_absolute():
        path = Path(event.cwd) / path
    if path.suffix != ".py" or not path.is_file():
        return {}
    try:
        source = path.read_text(encoding="utf-8")
    except OSError:
        return {}

    state = store.load()
    env_versions = state.get("env_versions") or {}
    findings = analyze_python_source(
        source,
        env_versions=env_versions,
        enable_marketing=enable_marketing,
    )
    ruff_output = _run_ruff_check(path) if findings or "pymc" in source else None

    if not findings and not ruff_output:
        return {}

    parts = [f"[pymc-plugin code-guard] Checks for {path.name}:"]
    for finding in findings[:10]:
        parts.append(f"- {finding.render()}")
    if ruff_output:
        parts.append("ruff findings:\n" + ruff_output)
    return format_post_tool_use(event.harness, "\n".join(parts), store, state)
