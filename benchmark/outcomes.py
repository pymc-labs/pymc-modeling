"""Protocol 5 (outcomes-v3.1): artifact-evaluated expert modeling outcome benchmarks.

Preserves Protocols 1-4 as a regression suite while evaluating open-ended,
multi-regime expert modeling tasks in an isolated assessor subprocess across
two tiers: Tier A (hard pass/fail on scientific outcomes, genuine persisted
inference.nc MCMC inference, independent faithfulness on <= 25 decision-critical
estimands, leakage-free validation, and reproducibility) and Tier B (unprompted
workflow-quality scorecard). Participant code is never executed on the assessor
host.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import math
import os
import random
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Any

from . import exposure, handoff, revisions

PROTOCOL = 5
PROTOCOL_VERSION = "outcomes-v3.1"
ARMS = revisions.ARMS
ORDERS = tuple(permutations(ARMS))
CONTRASTS = revisions.CONTRASTS
REQUEST = (
    "Read TASK.md and the files in inputs/. Write the requested deliverables into "
    "output/ without modifying inputs/ or any skill files."
)
DEFAULT_DEADLINE_SECONDS = 1500
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ArtifactSpec:
    """One declared participant deliverable inside `output/`."""

    name: str
    max_bytes: int
    required: bool = True
    kind: str = "json"


@dataclass(frozen=True)
class OutcomeCase:
    """Assessor-side outcome task instance. Only `prompt` and `inputs` are public."""

    task_id: str
    task_version: str
    regime: str
    runtime_profile: str
    prompt: str
    inputs: dict[str, bytes]
    artifact_specs: tuple[ArtifactSpec, ...]
    hidden: dict
    assessor_module: str
    deadline_seconds: int = DEFAULT_DEADLINE_SECONDS


def _registry() -> dict[str, tuple[str, Callable[[int], OutcomeCase]]]:
    """Return {task_id: (runtime_profile, builder)} for all registered outcome tasks."""
    from .tasks import (
        bambi_loo,
        causalpy_identification,
        extras_statespace,
        hsgp_scale,
        marketing_choice_clv,
        marketing_mmm_causal,
        mlops_restoration,
        pytensor_custom_ops,
    )

    modules = (
        hsgp_scale,
        extras_statespace,
        marketing_mmm_causal,
        marketing_choice_clv,
        bambi_loo,
        pytensor_custom_ops,
        causalpy_identification,
        mlops_restoration,
    )
    return {mod.TASK_ID: (mod.RUNTIME_PROFILE, mod.build_case) for mod in modules}


def outcome_tasks() -> dict[str, Callable[[int], OutcomeCase]]:
    return {task_id: builder for task_id, (_, builder) in _registry().items()}


def outcome_profiles() -> dict[str, str]:
    return {task_id: profile for task_id, (profile, _) in _registry().items()}


def schedule(seed: int, tasks: list[str], repeats: int):
    """Balanced three-arm matched schedule spanning simulated regimes."""

    def stream(label: str) -> random.Random:
        return random.Random(f"{PROTOCOL_VERSION}/{seed}/{label}")

    rng = stream("fixtures")
    prefixes = iter(rng.sample(range(1 << 60), len(tasks) * repeats))
    order_rng = {task: stream(f"{task}/order") for task in tasks}
    orders: dict[str, list[tuple[str, str, str]]] = {}
    for i in range(repeats):
        for task in tasks:
            if i % len(ORDERS) == 0:
                orders[task] = order_rng[task].sample(ORDERS, len(ORDERS))
            # Lower 4 bits deterministically cycle regimes across repeats so
            # every regime is represented cleanly in small and large studies.
            fixture_seed = (next(prefixes) << 4) | (i & 0xF)
            yield task, fixture_seed, orders[task][i % len(ORDERS)]


def casefiles(case: OutcomeCase) -> dict[str, bytes]:
    """Build the public read-only file map for a participant workspace."""
    files = {"TASK.md": (case.prompt.rstrip() + "\n").encode("utf-8")}
    for name, content in case.inputs.items():
        path = Path(name)
        if (
            path.is_absolute()
            or not path.parts
            or any(part.startswith(".") or part == ".." for part in path.parts)
            or name == "TASK.md"
        ):
            raise ValueError(f"invalid outcome fixture path: {name}")
        files[f"inputs/{name}"] = content
    return files


def _chmod_readonly_tree(root: Path) -> None:
    """Lock all files and directories under `root` to read-only modes."""
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_symlink():
            raise ValueError(f"unexpected symlink in read-only tree: {path}")
        if path.is_dir():
            path.chmod(0o555)
        elif path.is_file():
            executable = bool(path.stat().st_mode & 0o111)
            path.chmod(0o555 if executable else 0o444)
    if root.is_dir():
        root.chmod(0o555)
    elif root.is_file():
        root.chmod(0o444)


def cleanup_workspace(root: Path) -> None:
    """Make a read-only exported workspace writable again and remove it."""
    root = Path(root)
    if not root.exists():
        return
    if root.is_dir():
        root.chmod(0o700)
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            dp.chmod(0o700)
            for name in dirnames:
                (dp / name).chmod(0o700)
            for name in filenames:
                p = dp / name
                if not p.is_symlink():
                    p.chmod(0o600)
        shutil.rmtree(root)
    else:
        root.chmod(0o600)
        root.unlink()


def mount_policy(dest: Path, harness: str, treated: bool) -> dict[str, list[str]]:
    """Explicit read-only vs read-write mount specification for isolated workers."""
    dest = Path(dest).resolve()
    ro = [str(dest / "TASK.md"), str(dest / "inputs")]
    if treated:
        skill_top = exposure.SKILL_ROOTS[harness].parts[0]
        ro.append(str(dest / skill_top))
    return {
        "ro_binds": ro,
        "rw_binds": [str(dest / "output")],
    }


def export_workspace(
    dest: Path,
    files: dict[str, bytes],
    *,
    harness: str,
    arm: str,
    skill_source: Path,
    expected_sha256: str,
) -> dict[str, list[str]]:
    """Export an isolated outcome workspace with read-only inputs/skills and writable output/."""
    dest.mkdir(mode=0o700)
    treated = arm != "control"
    exposure.stage(
        dest,
        skill_source,
        harness,
        treated,
        expected_sha256=expected_sha256,
    )
    (dest / "inputs").mkdir(mode=0o700)
    (dest / "output").mkdir(mode=0o700)
    for rel, data in files.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)
    _chmod_readonly_tree(dest / "TASK.md")
    _chmod_readonly_tree(dest / "inputs")
    if treated:
        skill_top = exposure.SKILL_ROOTS[harness].parts[0]
        _chmod_readonly_tree(dest / skill_top)
    return mount_policy(dest, harness, treated)


def _read_regular_at(parent_fd: int, name: str, limit: int) -> tuple[bytes | None, str]:
    """Read a bounded regular non-symlink file relative to `parent_fd`."""
    try:
        fd = os.open(
            name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent_fd
        )
    except FileNotFoundError:
        return None, "missing"
    except OSError as exc:
        return (
            None,
            "unsafe_file"
            if exc.errno in {errno.ELOOP, errno.ENXIO, errno.EISDIR}
            else "intake_infrastructure",
        )
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None, "unsafe_file"
        if info.st_size > limit:
            return None, "oversize"
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(limit + 1)
        if len(data) > limit:
            return None, "oversize"
        return data, "present"
    except OSError:
        return None, "intake_infrastructure"
    finally:
        os.close(fd)


def _read_dir_zip_at(
    parent_fd: int, name: str, limit: int, max_files: int = 2000
) -> tuple[bytes | None, str]:
    """Pack a symlink-free, byte-bounded directory under `parent_fd` into ZIP bytes."""
    try:
        root_fd = os.open(
            name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd
        )
    except FileNotFoundError:
        return None, "missing"
    except OSError as exc:
        return (
            None,
            "unsafe_file"
            if exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.ENXIO}
            else "intake_infrastructure",
        )
    buf = io.BytesIO()
    total_bytes = 0
    file_count = 0
    stack: list[tuple[int, str]] = [(root_fd, "")]
    try:
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            while stack:
                cur_fd, rel_prefix = stack.pop()
                try:
                    entries = sorted(os.listdir(cur_fd))
                    for entry in entries:
                        if entry in {".", ".."}:
                            continue
                        st = os.lstat(entry, dir_fd=cur_fd)
                        rel_path = f"{rel_prefix}/{entry}" if rel_prefix else entry
                        if stat.S_ISLNK(st.st_mode):
                            return None, "unsafe_file"
                        if stat.S_ISDIR(st.st_mode):
                            sub_fd = os.open(
                                entry,
                                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=cur_fd,
                            )
                            stack.append((sub_fd, rel_path))
                        elif stat.S_ISREG(st.st_mode):
                            file_count += 1
                            if file_count > max_files:
                                return None, "oversize"
                            if total_bytes + st.st_size > limit:
                                return None, "oversize"
                            f_fd = os.open(
                                entry,
                                os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
                                dir_fd=cur_fd,
                            )
                            try:
                                with os.fdopen(f_fd, "rb", closefd=False) as f:
                                    data = f.read(limit - total_bytes + 1)
                            finally:
                                os.close(f_fd)
                            total_bytes += len(data)
                            if total_bytes > limit:
                                return None, "oversize"
                            zf.writestr(rel_path, data)
                        else:
                            return None, "unsafe_file"
                finally:
                    os.close(cur_fd)
        return buf.getvalue(), "present"
    except OSError:
        return None, "intake_infrastructure"
    finally:
        for fd, _ in stack:
            try:
                os.close(fd)
            except OSError:
                pass


def collect_artifacts(
    submission_dir: Path | None,
    specs: tuple[ArtifactSpec, ...],
) -> tuple[dict[str, bytes], dict[str, dict], str | None]:
    """Safely read declared artifacts from an operator-owned submission directory."""
    if submission_dir is None:
        meta = {
            spec.name: {"status": "missing", "sha256": None, "size": 0}
            for spec in specs
        }
        return {}, meta, "missing_submission_dir"
    submission_dir = Path(submission_dir)
    try:
        dir_fd = os.open(submission_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        meta = {
            spec.name: {"status": "missing", "sha256": None, "size": 0}
            for spec in specs
        }
        return {}, meta, "missing_submission_dir"
    except OSError as exc:
        err = (
            "unsafe_submission_dir"
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}
            else "intake_infrastructure"
        )
        return {}, {}, err

    payloads: dict[str, bytes] = {}
    meta: dict[str, dict] = {}
    try:
        for spec in specs:
            if "/" in spec.name or spec.name in {".", ".."}:
                raise ValueError(f"artifact spec must be a flat leaf name: {spec.name}")
            if spec.kind == "dir":
                raw, status = _read_dir_zip_at(dir_fd, spec.name, spec.max_bytes)
            else:
                raw, status = _read_regular_at(dir_fd, spec.name, spec.max_bytes)
            if status == "present" and raw is not None:
                payloads[spec.name] = raw
                meta[spec.name] = {
                    "status": "present",
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "size": len(raw),
                }
            else:
                meta[spec.name] = {
                    "status": status,
                    "sha256": None,
                    "size": 0,
                }
    finally:
        os.close(dir_fd)
    return payloads, meta, None


def assess(
    task_id: str,
    seed: int,
    submission_dir: Path | None,
    case: OutcomeCase | None = None,
    *,
    worker_python: str | None = None,
    timeout: int = 120,
) -> dict:
    """Evaluate a submitted artifact directory in an isolated assessor subprocess."""
    if case is None:
        case = outcome_tasks()[task_id](seed)
    payloads, meta, dir_error = collect_artifacts(submission_dir, case.artifact_specs)
    if dir_error == "intake_infrastructure":
        return {
            "pass": None,
            "reason": "intake_infrastructure",
            "task_version": case.task_version,
            "regime": case.regime,
            "artifacts": meta,
            "components": {},
            "metrics": {},
            "workflow": {},
        }
    if dir_error is not None:
        return {
            "pass": False,
            "reason": dir_error,
            "task_version": case.task_version,
            "regime": case.regime,
            "artifacts": meta,
            "components": {},
            "metrics": {},
            "workflow": {},
        }
    if any(m["status"] == "intake_infrastructure" for m in meta.values()):
        return {
            "pass": None,
            "reason": "intake_infrastructure",
            "task_version": case.task_version,
            "regime": case.regime,
            "artifacts": meta,
            "components": {},
            "metrics": {},
            "workflow": {},
        }

    ordered_items = []
    blob_parts = []
    for spec in case.artifact_specs:
        info = meta[spec.name]
        raw = payloads.get(spec.name, b"")
        ordered_items.append(
            {
                "name": spec.name,
                "status": info["status"],
                "size": len(raw),
                "sha256": info["sha256"],
            }
        )
        if raw:
            blob_parts.append(raw)

    header = (
        json.dumps(
            {
                "assessor_module": case.assessor_module,
                "task_id": case.task_id,
                "task_version": case.task_version,
                "regime": case.regime,
                "seed": seed,
                "hidden": case.hidden,
                "artifacts": ordered_items,
            },
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    stream = header + b"".join(blob_parts)
    exe = worker_python or sys.executable
    try:
        with tempfile.TemporaryDirectory(prefix="outcome-eval-") as temp:
            child = subprocess.run(
                [exe, "-I", str(HERE / "outcome_worker.py")],
                cwd=temp,
                env=handoff.consumer_environment(temp),
                input=stream,
                capture_output=True,
                timeout=timeout,
            )
            if child.returncode != 0:
                return {
                    "pass": None,
                    "reason": "assessor_infrastructure",
                    "stderr_tail": child.stderr.decode("utf-8", errors="replace")[
                        -400:
                    ],
                    "task_version": case.task_version,
                    "regime": case.regime,
                    "artifacts": meta,
                    "components": {},
                    "metrics": {},
                    "workflow": {},
                }
            evaluated = json.loads(child.stdout.decode("utf-8"))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {
            "pass": None,
            "reason": "assessor_infrastructure",
            "task_version": case.task_version,
            "regime": case.regime,
            "artifacts": meta,
            "components": {},
            "metrics": {},
            "workflow": {},
        }

    if not isinstance(evaluated, dict) or type(evaluated.get("pass")) is not bool:
        return {
            "pass": None,
            "reason": "assessor_infrastructure",
            "task_version": case.task_version,
            "regime": case.regime,
            "artifacts": meta,
            "components": {},
            "metrics": {},
            "workflow": {},
        }
    return {
        "pass": evaluated["pass"],
        "reason": evaluated.get("reason", "graded"),
        "task_version": case.task_version,
        "regime": case.regime,
        "artifacts": meta,
        "components": evaluated.get("components", {}),
        "metrics": evaluated.get("metrics", {}),
        "workflow": evaluated.get("workflow", {}),
    }


def _paired_continuous(
    pairs: dict[str, dict[str, dict]],
    metric_name: str,
    positive: str,
    negative: str,
) -> dict:
    """Within-case paired difference summary (positive - negative) for one metric."""
    diffs: list[float] = []
    pos_vals: list[float] = []
    neg_vals: list[float] = []
    for arms in pairs.values():
        m_pos = arms[positive].get("metrics", {}).get(metric_name)
        m_neg = arms[negative].get("metrics", {}).get(metric_name)
        if (
            isinstance(m_pos, (int, float))
            and isinstance(m_neg, (int, float))
            and math.isfinite(m_pos)
            and math.isfinite(m_neg)
        ):
            pos_vals.append(float(m_pos))
            neg_vals.append(float(m_neg))
            diffs.append(float(m_pos) - float(m_neg))
    n = len(diffs)
    if n == 0:
        return {
            "n_paired": 0,
            "mean_diff": None,
            "median_diff": None,
            "se_diff": None,
            "ci95_diff": None,
            f"mean_{positive}": None,
            f"mean_{negative}": None,
        }
    mean_d = statistics.fmean(diffs)
    med_d = statistics.median(diffs)
    se_d = statistics.stdev(diffs) / math.sqrt(n) if n > 1 else None
    ci95 = [mean_d - 1.96 * se_d, mean_d + 1.96 * se_d] if se_d is not None else None
    return {
        "n_paired": n,
        "mean_diff": mean_d,
        "median_diff": med_d,
        "se_diff": se_d,
        "ci95_diff": ci95,
        f"mean_{positive}": statistics.fmean(pos_vals),
        f"mean_{negative}": statistics.fmean(neg_vals),
    }


def _quality_weighted_speed(pairs: dict[str, dict[str, dict]]) -> dict[str, Any]:
    """Score speed strictly conditional on passing quality.

    A failed run scores 0.0 regardless of speed. A passing run scores
    ``clip(median_pass_time / run_time, 0.25, 2.0)`` within each matched case,
    so faster passing runs score higher while fast-but-bad runs score 0.0.
    """
    per_pair_scores: dict[str, dict[str, float | None]] = {}
    for pair_id, arms in pairs.items():
        pass_times = [
            float(arms[arm]["seconds"])
            for arm in ARMS
            if arms[arm].get("pass") is True
            and isinstance(arms[arm].get("seconds"), (int, float))
            and math.isfinite(arms[arm]["seconds"])
            and float(arms[arm]["seconds"]) > 0.0
        ]
        ref_time = statistics.median(pass_times) if pass_times else None
        pair_map: dict[str, float | None] = {}
        for arm in ARMS:
            passed = arms[arm].get("pass")
            sec = arms[arm].get("seconds")
            if passed is False:
                pair_map[arm] = 0.0
            elif (
                passed is True
                and ref_time is not None
                and isinstance(sec, (int, float))
                and math.isfinite(sec)
                and float(sec) > 0.0
            ):
                pair_map[arm] = float(min(2.0, max(0.25, ref_time / float(sec))))
            else:
                pair_map[arm] = None
        per_pair_scores[pair_id] = pair_map

    by_arm: dict[str, dict[str, float | int | None]] = {}
    for arm in ARMS:
        vals = [
            v
            for pair_map in per_pair_scores.values()
            if (v := pair_map[arm]) is not None
        ]
        secs = [
            float(arms[arm]["seconds"])
            for arms in pairs.values()
            if isinstance(arms[arm].get("seconds"), (int, float))
            and math.isfinite(arms[arm]["seconds"])
        ]
        by_arm[arm] = {
            "n": len(vals),
            "mean_score": statistics.fmean(vals) if vals else None,
            "median_seconds": statistics.median(secs) if secs else None,
            "mean_seconds": statistics.fmean(secs) if secs else None,
        }

    contrasts: dict[str, dict[str, Any]] = {}
    for pos, neg in CONTRASTS:
        diffs: list[float] = []
        pos_vals: list[float] = []
        neg_vals: list[float] = []
        for pair_map in per_pair_scores.values():
            vp, vn = pair_map[pos], pair_map[neg]
            if vp is not None and vn is not None:
                pos_vals.append(vp)
                neg_vals.append(vn)
                diffs.append(vp - vn)
        n = len(diffs)
        if n == 0:
            contrasts[f"{pos}_minus_{neg}"] = {
                "n_paired": 0,
                "mean_diff": None,
                "median_diff": None,
                "se_diff": None,
                "ci95_diff": None,
                f"mean_{pos}": None,
                f"mean_{neg}": None,
            }
        else:
            mean_d = statistics.fmean(diffs)
            se_d = statistics.stdev(diffs) / math.sqrt(n) if n > 1 else None
            contrasts[f"{pos}_minus_{neg}"] = {
                "n_paired": n,
                "mean_diff": mean_d,
                "median_diff": statistics.median(diffs),
                "se_diff": se_d,
                "ci95_diff": [mean_d - 1.96 * se_d, mean_d + 1.96 * se_d]
                if se_d is not None
                else None,
                f"mean_{pos}": statistics.fmean(pos_vals),
                f"mean_{neg}": statistics.fmean(neg_vals),
            }
    return {"by_arm": by_arm, "contrasts": contrasts}


def summarize(pairs: dict[str, dict[str, dict]], paired_binary) -> dict:
    """Summarize Protocol 5 three-arm outcome results: binary, continuous, speed-quality, and component audits."""
    binary_contrasts = {
        f"{pos}_minus_{neg}": paired_binary(pairs, pos, neg) for pos, neg in CONTRASTS
    }
    metric_names = sorted(
        {
            key
            for arms in pairs.values()
            for outcome in arms.values()
            for key, value in outcome.get("metrics", {}).items()
            if isinstance(value, (int, float)) and math.isfinite(value)
        }
    )
    continuous_contrasts = {
        f"{pos}_minus_{neg}": {
            metric: _paired_continuous(pairs, metric, pos, neg)
            for metric in metric_names
        }
        for pos, neg in CONTRASTS
    }
    component_names = sorted(
        {
            comp
            for arms in pairs.values()
            for outcome in arms.values()
            for comp in outcome.get("components", {})
        }
    )
    component_summary: dict[str, dict[str, dict[str, int]]] = {}
    subcheck_failures: dict[str, dict[str, int]] = {}
    for arm in ARMS:
        component_summary[arm] = {}
        fail_counts: Counter[str] = Counter()
        for comp in component_names:
            counts: Counter[str] = Counter()
            for arms in pairs.values():
                entry = arms[arm].get("components", {}).get(comp)
                if not isinstance(entry, dict) or entry.get("pass") is None:
                    counts["unknown"] += 1
                elif entry["pass"] is True:
                    counts["pass"] += 1
                else:
                    counts["fail"] += 1
                if isinstance(entry, dict):
                    for sub_k, sub_v in entry.get("checks", {}).items():
                        if sub_v is False:
                            fail_counts[f"{comp}.{sub_k}"] += 1
            component_summary[arm][comp] = dict(counts)
        subcheck_failures[arm] = dict(fail_counts)

    workflow_indicators = sorted(
        {
            ind
            for arms in pairs.values()
            for outcome in arms.values()
            for ind in outcome.get("workflow", {}).get("indicators", {})
        }
    )
    workflow_by_arm: dict[str, dict[str, dict[str, float | int | None]]] = {}
    for arm in ARMS:
        arm_wf: dict[str, dict[str, float | int | None]] = {}
        scores = [
            float(arms[arm]["workflow"]["tier_b_score"])
            for arms in pairs.values()
            if isinstance(
                arms[arm].get("workflow", {}).get("tier_b_score"), (int, float)
            )
        ]
        arm_wf["tier_b_score"] = {
            "n": len(scores),
            "mean": statistics.fmean(scores) if scores else None,
        }
        for ind in workflow_indicators:
            vals = [
                arms[arm]["workflow"]["indicators"][ind]
                for arms in pairs.values()
                if isinstance(arms[arm].get("workflow", {}).get("indicators"), dict)
                and ind in arms[arm]["workflow"]["indicators"]
                and arms[arm]["workflow"]["indicators"][ind] is not None
            ]
            arm_wf[ind] = {
                "n": len(vals),
                "true": sum(1 for v in vals if v),
                "rate": (sum(1 for v in vals if v) / len(vals)) if vals else None,
            }
        workflow_by_arm[arm] = arm_wf

    regimes = Counter(
        arms["control"].get("regime", "unknown") for arms in pairs.values()
    )
    speed_quality = _quality_weighted_speed(pairs)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "primary": "overall_and_continuous_metrics",
        "overall": binary_contrasts,
        "continuous_contrasts": continuous_contrasts,
        "speed_quality": speed_quality,
        "components_by_arm": component_summary,
        "subcheck_failures_by_arm": subcheck_failures,
        "workflow_by_arm": workflow_by_arm,
        "regimes_assessed": dict(regimes),
    }
