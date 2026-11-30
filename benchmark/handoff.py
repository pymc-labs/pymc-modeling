"""Bounded JSON transport and separate-process evaluator for handoff-v1."""

import errno
import hashlib
import importlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

MODULES = {"pymc-modeling": "group_handoff", "pymc-mlflow": "tracked_handoff"}
MAX_BYTES = 16 << 20
HERE = Path(__file__).resolve().parent


def module(task):
    return importlib.import_module(f"benchmark.{MODULES[task]}")


def materials(files, task, case):
    files["TASK.md"] += (
        "\n## Independent artifact handoff (v1)\n\n"
        + module(task).INSTRUCTIONS.strip()
        + "\n"
    ).encode()
    files["handoff_model.py"] = (HERE / "handoff_model.py").read_bytes()
    if task == "pymc-modeling":
        config = module(task).public_config(case)
        files["handoff_model.py"] += (
            "\nMODEL_CONFIG = " + repr(config) + "\n"
        ).encode()
    return files


def applicable(task, case):
    return task != "pymc-mlflow" or case.answer["run_id"] is not None


def read_submission(path, limit):
    """Read a bounded regular file from the operator-owned inbox, never following the leaf."""
    if path is None:
        return None, "missing"
    return _read_leaf(path, limit, None)


def observe_submission(path, limit=None):
    """Observe a leaf relative to its assessor directory; no limit means presence only."""
    if path is None:
        return None, "intake_infrastructure"
    try:
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return None, "intake_infrastructure"
    try:
        if limit is not None:
            return _read_leaf(path.name, limit, parent)
        try:
            os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return None, "missing"
        except OSError:
            return None, "intake_infrastructure"
        return None, "present"
    finally:
        os.close(parent)


def _read_leaf(path, limit, parent):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
    except FileNotFoundError:
        return None, "missing"
    except OSError as exc:
        return None, "unsafe_file" if exc.errno in {
            errno.ELOOP,
            errno.ENXIO,
        } else "intake_infrastructure"
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None, "unsafe_file"
        if info.st_size > limit:
            return None, "oversize"
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(limit + 1)
        return (None, "oversize") if len(data) > limit else (data, None)
    except OSError:
        return None, "intake_infrastructure"
    finally:
        os.close(fd)


def record(passed, reason, sha=None):
    return {"pass": passed, "reason": reason, "sha256": sha}


def assess(task, seed, path, case=None, *, reader=read_submission):
    from .catalog import TASKS

    if case is None:
        case = TASKS[task](seed)
    if not applicable(task, case):
        return record(None, "not_applicable")
    raw, reason = reader(path, MAX_BYTES)
    if reason:
        return record(None if reason == "intake_infrastructure" else False, reason)
    sha = hashlib.sha256(raw).hexdigest()
    # No worker path, training observations, tracking store or credentials.
    context = module(task).context(case) if task == "pymc-modeling" else None
    header = json.dumps([task, seed, case.answer, context]).encode() + b"\n"
    try:
        with tempfile.TemporaryDirectory(prefix="handoff-") as temp:
            env = {
                "HOME": temp,
                "TMPDIR": temp,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "PYTENSOR_FLAGS": "cxx=,mode=FAST_COMPILE",
                "PATH": os.defpath,
            }
            child = subprocess.run(
                [sys.executable, "-I", str(HERE / "handoff_worker.py")],
                cwd=temp,
                env=env,
                input=header + raw,
                capture_output=True,
                timeout=90,
            )
            if child.returncode:
                return record(None, "consumer_infrastructure", sha)
            passed, reason = json.loads(child.stdout)
            if type(passed) is not bool or not isinstance(reason, str):
                raise ValueError("invalid consumer result")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return record(None, "consumer_infrastructure", sha)
    return record(passed, reason, sha)
