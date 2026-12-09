"""Kernel-isolated read-only worker sandbox via bubblewrap for Protocol 5."""

from __future__ import annotations

import asyncio
import glob
import os
import shutil
import signal
import subprocess
from functools import cache
from pathlib import Path

TOOLS = [
    {
        "name": "worker_read",
        "label": "worker_read",
        "description": (
            "Read a file in /work, or skill://name[/relative/path] for a discovered "
            "skill and its references."
        ),
        "loadMode": "essential",
        "readsSkillUris": True,
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "worker_shell",
        "label": "worker_shell",
        "description": (
            "Run a Bash command in /work (the current directory). /work/inputs and "
            "any skill files are read-only; write deliverables into /work/output and "
            "scratch files into /tmp. Local Python and scientific libraries are on "
            "PATH. No network."
        ),
        "loadMode": "essential",
        "readsSkillUris": False,
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    },
]

TOOL_NAMES = frozenset(t["name"] for t in TOOLS)


@cache
def find_bwrap() -> str:
    env_bin = os.environ.get("BWRAP_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("bwrap")
    if found:
        return found
    matches = sorted(glob.glob("/nix/store/*-bubblewrap-*/bin/bwrap"))
    if matches:
        return matches[-1]
    raise FileNotFoundError("bubblewrap (bwrap) binary not found")


def _store_root(exe: str) -> str | None:
    resolved = Path(exe).resolve()
    parts = resolved.parts
    if len(parts) >= 4 and parts[1] == "nix" and parts[2] == "store":
        return f"/nix/store/{parts[3]}"
    return None


@cache
def _nix_sandbox_env() -> tuple[list[str], dict[str, str], str]:
    """Discover Nix store closure for bash/coreutils/grep/find/gcc-lib cleanly."""
    bins = {}
    for name in ("bash", "ls", "grep", "find"):
        path = shutil.which(name)
        if not path:
            # Fallback to Nix store globs when minimal PATH lacks find/grep
            patterns = {
                "bash": "/nix/store/*-bash-interactive-*/bin/bash",
                "ls": "/nix/store/*-coreutils-full-*/bin/ls",
                "grep": "/nix/store/*-gnugrep-*/bin/grep",
                "find": "/nix/store/*-findutils-*/bin/find",
            }
            hits = sorted(glob.glob(patterns[name]))
            if not hits:
                raise FileNotFoundError(f"cannot locate {name} for worker sandbox")
            path = hits[-1]
        bins[name] = str(Path(path).resolve())

    roots = sorted({r for p in bins.values() if (r := _store_root(p)) is not None})
    gcc_libs = sorted(glob.glob("/nix/store/*-gcc-*-lib"))
    if gcc_libs:
        roots.append(gcc_libs[-1])
    glibc_dirs = sorted(glob.glob("/nix/store/*-glibc-*/lib64"))
    glibc_root = str(Path(glibc_dirs[-1]).parent) if glibc_dirs else None
    if glibc_root:
        roots.append(glibc_root)

    nix_store = shutil.which("nix-store")
    if nix_store and roots:
        closure = subprocess.check_output(
            [nix_store, "-qR", *sorted(set(roots))], text=True
        ).splitlines()
    else:
        closure = sorted(set(roots))

    # Identify libgcc dir inside closure for LD_LIBRARY_PATH (needed by NumPy/PyMC/nutpie)
    lib_dirs = ["/opt/runtime/lib"]
    for p in closure:
        if "-gcc-" in p and p.endswith("-lib") and Path(p, "lib").is_dir():
            lib_dirs.append(f"{p}/lib")
    if gcc_libs and f"{gcc_libs[-1]}/lib" not in lib_dirs:
        lib_dirs.append(f"{gcc_libs[-1]}/lib")

    path_dirs = ["/opt/runtime/bin"] + [
        str(Path(bins[k]).parent) for k in ("bash", "ls", "grep", "find")
    ]
    meta = {
        "bash": bins["bash"],
        "lib64": f"{glibc_root}/lib64" if glibc_root else "/lib64",
        "PATH": ":".join(dict.fromkeys(path_dirs)),
        "LD_LIBRARY_PATH": ":".join(dict.fromkeys(lib_dirs)),
    }
    return closure, meta, find_bwrap()


def build_bwrap_args(prefix: Path, work: Path, cmd: list[str]) -> list[str]:
    """Construct bwrap command with kernel-enforced read-only /work and rw /work/output."""
    prefix = Path(prefix).resolve()
    work = Path(work).resolve()
    output_dir = work / "output"
    if not output_dir.is_dir():
        raise ValueError(f"outcome workspace missing output/ directory: {work}")

    closure, meta, bwrap = _nix_sandbox_env()
    args = [
        bwrap,
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
    ]
    for store_path in closure:
        args += ["--ro-bind", store_path, store_path]
    args += [
        "--dir",
        "/bin",
        "--ro-bind",
        meta["bash"],
        "/bin/bash",
        "--symlink",
        "bash",
        "/bin/sh",
        "--symlink",
        meta["lib64"],
        "/lib64",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/tmp/home",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--ro-bind",
        str(prefix),
        "/opt/runtime",
        # Entire workspace (TASK.md, inputs/, staged skills) is read-only at the VFS layer.
        "--ro-bind",
        str(work),
        "/work",
        # Only /work/output is writable inside /work (plus ephemeral /tmp).
        "--bind",
        str(output_dir),
        "/work/output",
        "--chdir",
        "/work",
        "--setenv",
        "PATH",
        meta["PATH"],
        "--setenv",
        "LD_LIBRARY_PATH",
        meta["LD_LIBRARY_PATH"],
        "--setenv",
        "HOME",
        "/tmp/home",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "LC_ALL",
        "C",
        "--setenv",
        "MPLBACKEND",
        "Agg",
        "--setenv",
        "PYTENSOR_FLAGS",
        "cxx=,base_compiledir=/tmp/compiler",
        "--setenv",
        "NUMBA_CACHE_DIR",
        "/tmp/numba",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "PIP_NO_INDEX",
        "1",
        "--setenv",
        "MLFLOW_DISABLE_AGENT_HINT",
        "1",
        "--",
        *cmd,
    ]
    return args


async def run_worker(
    prefix: Path,
    work: Path,
    cmd: list[str],
    *,
    timeout: float = 240.0,
    max_output: int = 96000,
) -> tuple[int, str]:
    """Execute one command inside the read-only-inputs worker sandbox."""
    argv = build_bwrap_args(prefix, work, cmd)
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        async with asyncio.timeout(timeout):
            out = bytearray()
            assert proc.stdout is not None
            while chunk := await proc.stdout.read(16384):
                if len(out) < max_output:
                    out.extend(chunk[: max_output - len(out)])
            return await proc.wait(), out.decode("utf-8", errors="replace")
    finally:
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
