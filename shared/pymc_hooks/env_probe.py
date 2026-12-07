"""SessionStart hook: read-only PyMC ecosystem version and compatibility probe."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .adapter import NormalizedEvent, SessionStateStore, format_session_start

TRACKED_PACKAGES = (
    "pymc",
    "pytensor",
    "arviz",
    "arviz-stats",
    "arviz-plots",
    "pymc-extras",
    "pymc-marketing",
    "bambi",
    "causalpy",
    "nutpie",
    "preliz",
    "mlflow",
    "jax",
    "numba",
    "h5netcdf",
)

_PROBE_SCRIPT = "\n".join(
    [
        "import importlib.metadata as m, json, platform",
        f"pkgs = {TRACKED_PACKAGES!r}",
        "out = {'python': platform.python_version()}",
        "for p in pkgs:",
        "    try:",
        "        out[p] = m.version(p)",
        "    except m.PackageNotFoundError:",
        "        pass",
        "print(json.dumps(out))",
    ]
)


def find_python_executable(cwd: str) -> str | None:
    """Locate the consuming workspace's Python executable without mutating it."""
    candidates: list[Path] = []
    for env_var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        val = os.environ.get(env_var)
        if val:
            candidates.append(Path(val) / "bin" / "python")
            candidates.append(Path(val) / "Scripts" / "python.exe")

    workspace = Path(cwd)
    for rel in (
        ".venv/bin/python",
        "venv/bin/python",
        ".pixi/envs/default/bin/python",
        ".venv/Scripts/python.exe",
    ):
        candidates.append(workspace / rel)

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    return shutil.which("python3") or shutil.which("python")


def probe_environment(cwd: str, timeout: float = 4.0) -> tuple[str | None, dict[str, str]]:
    """Run a fast, non-importing importlib.metadata version probe."""
    exe = find_python_executable(cwd)
    if not exe:
        return None, {}
    try:
        proc = subprocess.run(
            [exe, "-c", _PROBE_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return exe, {}
    if proc.returncode != 0 or not proc.stdout.strip():
        return exe, {}
    try:
        data = json.loads(proc.stdout)
        if isinstance(data, dict):
            return exe, {str(k): str(v) for k, v in data.items()}
    except ValueError:
        pass
    return exe, {}


def _major_minor(version_str: str | None) -> tuple[int, int] | None:
    if not version_str:
        return None
    parts = version_str.split(".")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return None


def build_compatibility_notes(versions: dict[str, str]) -> dict[str, str]:
    """Return keyed API-era and compatibility notes for installed versions."""
    notes: dict[str, str] = {}
    arviz_mm = _major_minor(versions.get("arviz"))
    if arviz_mm is not None:
        if arviz_mm >= (1, 0):
            notes["arviz_datatree"] = (
                'ArviZ 1.x detected: use xarray.DataTree mapping access (idata["posterior"], idata["sample_stats"]).'
            )
        else:
            notes["arviz_legacy"] = (
                "ArviZ <1.0 detected (legacy InferenceData API): verify signatures before using DataTree idioms."
            )

    pymc_mm = _major_minor(versions.get("pymc"))
    pmm_mm = _major_minor(versions.get("pymc-marketing"))
    if pmm_mm is not None and pymc_mm is not None:
        if pmm_mm == (1, 2) and pymc_mm >= (6, 4):
            notes["pymc_marketing_pin_skew"] = (
                "Compatibility warning: pymc-marketing 1.2.x declares PyMC >=6.3.1,<6.4.0; inspect installed APIs carefully."
            )
    if pymc_mm is not None and pymc_mm < (6, 0):
        notes["pymc_legacy"] = (
            f"PyMC {versions['pymc']} detected (<6.0): modern PyMC 6 DataTree guidance may differ; check installed signatures."
        )
    if "nutpie" in versions:
        notes["nutpie_available"] = (
            f"nutpie {versions['nutpie']} available: prefer nutpie when compatible."
        )
    if ("pymc" in versions or "pymc-marketing" in versions) and "h5netcdf" not in versions:
        notes["h5netcdf_missing"] = (
            "h5netcdf not detected: check available xarray NetCDF engines before calling idata.to_netcdf()."
        )
    return notes


def run_env_probe(
    event: NormalizedEvent,
    store: SessionStateStore,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Execute SessionStart probe, deduplicating across multiple PyMC plugins."""
    if os.environ.get("PYMC_HOOK_ENV_PROBE") == "0":
        return {}
    state = store.load()
    if state.get("env_probe_done") and not force:
        return {}

    exe, versions = probe_environment(event.cwd)
    state["env_probe_done"] = True
    state["env_python"] = exe or ""
    state["env_versions"] = versions
    store.save(state)

    ecosystem_present = [pkg for pkg in TRACKED_PACKAGES if pkg in versions]
    if not ecosystem_present:
        return {}

    pkg_summary = ", ".join(f"{pkg}=={versions[pkg]}" for pkg in ecosystem_present)
    lines = [
        f"[pymc-plugin env-probe] Python {versions.get('python', 'unknown')} ({exe})",
        f"Installed PyMC ecosystem: {pkg_summary}",
    ]
    for note in build_compatibility_notes(versions).values():
        lines.append(f"- {note}")
    lines.append(
        "- Respect existing environment pins; do not install or downgrade packages without user confirmation."
    )
    return format_session_start(event.harness, "\n".join(lines))
