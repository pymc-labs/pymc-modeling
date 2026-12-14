"""Run stock OMP RPC inside nested bubblewrap on a private loopback relay."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryFile

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "openai-codex/gpt-6.2-sol"
DEFAULT_THINKING = "high"
RPC_LIMIT = 8 << 20

OMP_BASE_FLAGS = (
    "--mode",
    "rpc",
    "--no-extensions",
    "--no-title",
    "--no-lsp",
    "--no-rules",
    "--no-context-files",
    "--no-session",
    "--offline",
    "--no-pty",
    "--config",
    "/config.yml",
)


@cache
def _omp_runtime() -> tuple[str, str, list[str]]:
    omp_bin = shutil.which("omp")
    bash_bin = shutil.which("bash")
    if not omp_bin or not bash_bin:
        raise FileNotFoundError("omp and bash must be available on host PATH")
    omp = Path(omp_bin).resolve()
    shell = Path(bash_bin).resolve()
    closure = subprocess.check_output(
        ["nix-store", "-qR", str(omp.parents[1]), str(shell.parents[1])], text=True
    ).splitlines()
    return str(omp), str(shell), closure


def _put(stream, data: bytes) -> None:
    stream.write(data)
    stream.seek(0)


async def _start_omp(
    bwrap: str,
    work: str,
    trace: str,
    port: int,
    omp: str,
    shell: str,
    model: str,
    thinking: str,
    closure: tuple[str, ...],
):
    models_yml = (
        "providers:\n  openai-codex:\n"
        f"    baseUrl: http://127.0.0.1:{port}\n"
        "    apiKey: benchmark-loopback-not-a-credential\n"
    )
    with (
        TemporaryFile(dir="/dev/shm") as model_f,
        TemporaryFile(dir="/dev/shm") as opts_f,
    ):
        _put(model_f, models_yml.encode())
        args = [
            "--unshare-user",
            "--unshare-pid",
            "--unshare-uts",
            "--unshare-ipc",
            "--disable-userns",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--tmpfs",
            "/",
            "--dir",
            "/nix/store",
        ]
        for path in closure:
            args += ["--ro-bind", path, path]
        args += [
            "--ro-bind",
            shell,
            "/bin/sh",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/home/empty",
            "--dir",
            "/agent",
            "--ro-bind-data",
            str(model_f.fileno()),
            "/agent/models.yml",
            "--ro-bind",
            work,
            "/work",
            "--bind",
            trace,
            "/trace",
            "--ro-bind",
            str(HERE / "config.yml"),
            "/config.yml",
            "--ro-bind",
            str(HERE / "observe_payload.ts"),
            "/observe.ts",
            "--chdir",
            "/work",
            "--setenv",
            "HOME",
            "/home/empty",
            "--setenv",
            "PATH",
            "/bin",
            "--setenv",
            "PI_CODING_AGENT_DIR",
            "/agent",
            "--setenv",
            "PI_TEST_RUNTIME",
            "1",
            "--setenv",
            "PI_AUTO_QA",
            "0",
            "--setenv",
            "PI_CODEX_WEBSOCKET",
            "0",
            "--setenv",
            "NO_COLOR",
            "1",
        ]
        _put(opts_f, b"\0".join(map(os.fsencode, args)) + b"\0")
        return await asyncio.create_subprocess_exec(
            bwrap,
            "--args",
            str(opts_f.fileno()),
            "--",
            omp,
            *OMP_BASE_FLAGS,
            "--model",
            model,
            "--thinking",
            thinking,
            "--tools=,",
            "--extension",
            "/observe.ts",
            pass_fds=(opts_f.fileno(), model_f.fileno()),
        )


async def _copy(reader, writer) -> None:
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()
    writer.write_eof()


async def _bridge(
    bwrap: str,
    work: str,
    trace: str,
    socket_path: str,
    omp: str,
    shell: str,
    model: str,
    thinking: str,
    *closure: str,
) -> int:
    async def relay(reader, writer):
        upstream = None
        try:
            source, upstream = await asyncio.open_unix_connection(socket_path)
            outgoing = asyncio.create_task(_copy(reader, upstream))
            incoming = asyncio.create_task(_copy(source, writer))
            try:
                await asyncio.gather(outgoing, incoming)
            finally:
                outgoing.cancel()
                incoming.cancel()
                await asyncio.gather(outgoing, incoming, return_exceptions=True)
        except OSError:
            pass
        finally:
            writer.close()
            if upstream is not None:
                upstream.close()

    server = await asyncio.start_server(relay, "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        proc = await _start_omp(
            bwrap, work, trace, port, omp, shell, model, thinking, closure
        )
        return await proc.wait()


async def open_harness(
    work: Path,
    state_dir: Path,
    socket_path: Path,
    *,
    model: str = DEFAULT_MODEL,
    thinking: str = DEFAULT_THINKING,
):
    """Start a fresh isolated OMP RPC harness connected only to `socket_path`."""
    from .sandbox import find_bwrap

    work, state_dir, socket_path = (
        Path(p).resolve() for p in (work, state_dir, socket_path)
    )
    if state_dir.is_relative_to(work) or socket_path.is_relative_to(work):
        raise ValueError(
            "assessor state and socket must be outside the participant workspace"
        )
    state_dir.mkdir(mode=0o700, exist_ok=True)
    trace = state_dir / "trace"
    trace.mkdir(mode=0o700)
    omp, shell, closure = _omp_runtime()
    bwrap = find_bwrap()
    stderr = os.open(
        state_dir / "omp.stderr", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    try:
        return await asyncio.create_subprocess_exec(
            bwrap,
            "--unshare-user",
            "--unshare-net",
            "--die-with-parent",
            "--clearenv",
            "--ro-bind",
            "/",
            "/",
            "--bind",
            str(trace),
            str(trace),
            "--proc",
            "/proc",
            "--tmpfs",
            "/dev/shm",
            "--",
            sys.executable,
            "-B",
            "-S",
            str(Path(__file__).resolve()),
            bwrap,
            str(work),
            str(trace),
            str(socket_path),
            omp,
            shell,
            model,
            thinking,
            *closure,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=stderr,
            limit=RPC_LIMIT,
            start_new_session=True,
            env={},
        )
    finally:
        os.close(stderr)


async def close_harness(proc) -> int:
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    if proc.stdin is not None:
        proc.stdin.close()
    if proc.stdout is not None:
        while await proc.stdout.read(65536):
            pass
    return await proc.wait()


if __name__ == "__main__":
    status = asyncio.run(_bridge(*sys.argv[1:]))
    raise SystemExit(status if status >= 0 else 128 - status)
