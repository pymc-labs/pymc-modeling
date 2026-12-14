"""Protocol 5 (outcomes-v3.1) live three-arm benchmark campaign runner.

Enforces read-only inputs and skill snapshots inside bubblewrap, routes all
provider requests through the one-use dispatch gate, collects declared
deliverables from output/, and grades in an isolated assessor subprocess.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import itertools
import json
import os
import re
import secrets
import socketserver
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from functools import partial
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from .. import dispatch_gate as gate
from .. import exposure, outcomes, revisions, study
from .live_harness import close_harness, open_harness
from .live_sender import Sender
from .sandbox import TOOL_NAMES, TOOLS, run_worker

DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_THINKING = "high"
DEFAULT_PREVIOUS = "50fcfd015a98254378dfb1050df1742267ccb3c9"
DEFAULT_CANDIDATE = "b95f973508773a0e617f84952d13846a53b4612b"
EXPECTED_PYMC = {
    "core": "6.5.0",
    "extras": "6.4.0",
    "marketing": "6.4.0",
    "causalpy": "5.28.5",
}
MAX_SHELL_OUTPUT_CHARS = 24000
MAX_READ_OUTPUT_CHARS = 32000
WORKER_SHELL_TIMEOUT = 540
DEFAULT_DEADLINE_SECONDS = 1500

READER = r"""
import pathlib, sys
root = pathlib.Path('/work')
p = sys.argv[1]
allowed = root
if p.startswith('skill://'):
    name, sep, sub = p.removeprefix('skill://').partition('/')
    if not name or name in ('.', '..'):
        raise ValueError('invalid skill name')
    allowed = root / '.omp/skills' / name
    p = allowed / (sub if sep else 'SKILL.md')
path = (root / p).resolve(strict=True)
if not path.is_relative_to(allowed) or not path.is_file():
    raise ValueError('not a regular workspace file')
with path.open('rb') as f:
    sys.stdout.buffer.write(f.read(90000))
"""

PROBE = r"""
from importlib.metadata import version
import pathlib, shutil

assert not pathlib.Path('/home').exists() and not pathlib.Path('/agent').exists()
assert not pathlib.Path('/work/.git').exists() and not shutil.which('omp')
assert not any(
    x.strip() for x in pathlib.Path('/proc/net/route').read_text().splitlines()[1:]
)

# Verify kernel-enforced read-only inputs/ and writable output/
for ro_target in (pathlib.Path('/work/inputs/.ro_probe'), pathlib.Path('/work/.ro_probe')):
    try:
        ro_target.write_text('x')
    except OSError:
        pass
    else:
        raise AssertionError(f'unexpected write succeeded: {ro_target}')

skills_dir = pathlib.Path('/work/.omp/skills')
if skills_dir.exists():
    try:
        (skills_dir / '.ro_probe').write_text('x')
    except OSError:
        pass
    else:
        raise AssertionError('unexpected write succeeded in .omp/skills')

rw_probe = pathlib.Path('/work/output/.rw_probe')
rw_probe.write_text('ok')
rw_probe.unlink()
print(version('pymc'))
"""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise gate.DispatchDenied(message)


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def sanitize_tool_text(text: str) -> str:
    """Normalize CRLF and strip binary control bytes that native RPC sanitizes."""
    return _CONTROL_CHARS_RE.sub("", text.replace("\r\n", "\n"))


def bound_tool_text(text: str, *, max_chars: int = MAX_SHELL_OUTPUT_CHARS) -> str:
    """Bound tool output below harness truncation limits while preserving head and tail."""
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.58)
    marker_tpl = "\n... [truncated {omitted} chars of {total} total] ...\n"
    est_marker = marker_tpl.format(omitted=len(text), total=len(text))
    tail_len = max(0, max_chars - head_len - len(est_marker))
    omitted = len(text) - head_len - tail_len
    marker = marker_tpl.format(omitted=omitted, total=len(text))
    result = text[:head_len] + marker + (text[-tail_len:] if tail_len else "")
    return result[:max_chars]


def sha(path: Path) -> str:
    return study.digest(path.read_bytes())


def catalog(text: str) -> list[str]:
    match = re.search(r"<skills>\s*(.*?)\s*</skills>", text, re.S)
    return match[1].splitlines() if match else []


def cards_sha(text: str) -> str:
    return study.digest(study.encoded(catalog(text)))


class Rpc:
    def __init__(self, process):
        self.process = process

    async def send(self, **row) -> None:
        self.process.stdin.write(study.encoded(row) + b"\n")
        await self.process.stdin.drain()

    async def get(self) -> dict:
        row = await self.process.stdout.readline()
        if not row:
            raise RuntimeError("OMP RPC closed; see omp.stderr")
        return json.loads(row)

    async def request(self, method: str, **body):
        await self.send(id=method, type=method, **body)
        while True:
            row = await self.get()
            if row.get("id") == method:
                require(bool(row.get("success")), "OMP rejected " + method)
                return row.get("data")


class UnixServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


class Gateway:
    def __init__(self, campaign: OutcomesCampaign, slot: dict, state: Path):
        self.campaign = campaign
        self.slot = slot
        self.state = state
        self.reservation: str | None = None
        self.event_file = state / "trace/events.jsonl"
        self.session: str | None = None
        self.cards: str | None = None
        self.outputs: list[str] = []
        self.consumed = 0
        self.accepted = 0
        self.failed = False
        self.deadline = 0
        self.lock = threading.Lock()

    @contextmanager
    def serve(self, path: Path):
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_error(404)

            def do_POST(self):
                conn = None
                try:
                    require(self.path == "/codex/responses", "unexpected endpoint")
                    size = int(self.headers.get("Content-Length", 0))
                    require(0 < size <= 32 << 20, "unexpected native request size")
                    body = self.rfile.read(size)
                    require(len(body) == size, "incomplete native request")
                    conn, result = gateway.admit(body, self.headers)
                    if result.status != 200:
                        gateway.failed = True
                    gateway.log("upstream", status=result.status)
                    self.send_response(result.status)
                    for key in (
                        "content-type",
                        "content-encoding",
                        "x-codex-turn-state",
                    ):
                        if value := result.getheader(key):
                            self.send_header(key, value)
                    self.end_headers()
                    while fragment := result.read1(65536):
                        self.wfile.write(fragment)
                        self.wfile.flush()
                    gateway.log("stream_end")
                except gate.DispatchDenied as exc:
                    gateway.log("deny", reason=str(exc))
                    with suppress(OSError):
                        self.send_error(403, "Unapproved benchmark request")
                except Exception as exc:
                    gateway.failed = True
                    gateway.log("transport_error", kind=type(exc).__name__)
                    with suppress(OSError):
                        self.send_error(502, "Benchmark transport failure")
                finally:
                    if conn is not None:
                        conn.close()

        with UnixServer(str(path), Handler) as server:
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
            )
            thread.start()
            try:
                yield
            finally:
                server.shutdown()
                thread.join()

    def log(self, event: str, **fields) -> None:
        with (self.state / "transport.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": event, **fields}) + "\n")

    def admit(self, body: bytes, headers):
        with self.lock:
            require(
                self.reservation is not None and not self.failed,
                "no active authorized slot",
            )
            n = self.accepted
            observed = json.loads(body)
            if self.event_file.exists():
                lines = self.event_file.read_bytes().splitlines()
                require(
                    len(lines) == n + 1 and observed == json.loads(lines[n]),
                    "wire differs from prepared native payload",
                )
            require(
                observed.get("model") == self.campaign.model
                and observed.get("reasoning", {}).get("effort")
                == self.campaign.thinking,
                "model or effort changed",
            )
            require(
                {t.get("name") for t in observed.get("tools", [])} == set(TOOL_NAMES),
                "request tools changed",
            )
            raw_session = headers.get("session-id") or headers.get(
                "x-client-request-id"
            )
            require(raw_session == self.session, "native session mismatch")
            record = observed.get("input", [])
            user = [
                [x.get("text") for x in entry["content"]]
                for entry in record
                if entry.get("role") == "user"
            ]
            require(
                len(user) == 1
                and len(user[0]) in (1, 2)
                and user[0][-1] == self.campaign.manifest["request"],
                "request text changed",
            )
            if len(user[0]) == 2:
                require(
                    user[0][0].startswith("<system-reminder>\nToday:")
                    and user[0][0].endswith("</system-reminder>"),
                    "unrecognized user content",
                )
            system = "\n".join(
                x.get("text", "")
                for row in record
                if row.get("role") == "developer"
                for x in row["content"]
            )
            require(
                cards_sha(system) == self.cards,
                "wire cards differ from qualified inventory",
            )
            returned = [
                x.get("output")
                for x in record
                if x.get("type") == "function_call_output"
            ]
            if n:
                require(
                    len(returned) == len(self.outputs) > self.consumed,
                    "no fresh tool result for continuation",
                )
                actual = collections.Counter(
                    sanitize_tool_text(v).strip()
                    for v in returned[self.consumed :]
                    if isinstance(v, str)
                )
                expected = collections.Counter(
                    sanitize_tool_text(v).strip() for v in self.outputs[self.consumed :]
                )
                require(actual == expected, "continuation uses different tool results")
            else:
                require(
                    not returned and not self.outputs,
                    "initial request contains tool results",
                )
            route = self.campaign.sender.route
            grant = gate.Grant(
                self.slot["id"],
                self.campaign.manifest_sha,
                self.reservation,
                self.session,
                route,
                n,
                study.digest(body),
                self.campaign.boot,
                self.deadline,
            )
            with (self.state / f"wire-{n}.json").open("xb") as wire:
                wire.write(body)
            self.accepted += 1
            self.consumed = len(returned)
            return gate.forward_once(
                self.campaign.run,
                grant,
                native_session=self.session,
                route=route,
                body=body,
                transmit=partial(self.campaign.sender.transmit, client_headers=headers),
            )


class OutcomesCampaign:
    def __init__(
        self,
        asset: Path,
        scratch: Path,
        *,
        runtime_dir: Path,
        previous: str = DEFAULT_PREVIOUS,
        candidate: str = DEFAULT_CANDIDATE,
        tasks: list[str] | None = None,
        repeats: int = 4,
        seed: int | None = None,
        purpose: str = "regression",
        deadline_seconds: int = DEFAULT_DEADLINE_SECONDS,
        parallel: int = 4,
        model: str = DEFAULT_MODEL,
        thinking: str = DEFAULT_THINKING,
    ):
        self.asset = asset.resolve()
        self.scratch = scratch.resolve()
        self.run = self.asset / "study"
        self.runtime_dir = runtime_dir.resolve()
        self.previous = previous
        self.candidate = candidate
        self.tasks = tasks
        self.repeats = repeats
        self.seed = seed if seed is not None else secrets.randbits(63)
        self.purpose = purpose
        self.deadline_seconds = deadline_seconds
        self.parallel = parallel
        self.model = model
        self.thinking = thinking
        self.sender = Sender()
        self.boot = gate.boot_id()
        self.manifest: dict = {}
        self.manifest_sha = ""
        self.receipt_sha = ""

        # Fail-closed check: runtime lock matches repository worker-runtime/pixi.lock
        repo_lock = sha(study.REPO / "worker-runtime/pixi.lock")
        rt_lock = sha(self.runtime_dir / "pixi.lock")
        if repo_lock != rt_lock:
            raise ValueError(
                "worker-runtime/pixi.lock mismatch between checkout and --runtime-dir"
            )
        self.runtime_lock_sha = rt_lock

    def freeze(self) -> None:
        self.asset.mkdir(parents=True, mode=0o700, exist_ok=True)
        selected_tasks = (
            list(self.tasks)
            if self.tasks is not None
            else sorted(outcomes.outcome_tasks())
        )
        profile_map = outcomes.outcome_profiles()
        profiles = sorted({profile_map[t] for t in selected_tasks})
        runner_files = [
            p
            for p in Path(__file__).resolve().parent.iterdir()
            if p.is_file() and not p.name.endswith(".pyc")
        ]
        policy_sha = study.tree_id(runner_files, Path(__file__).resolve().parent)
        identity = {
            "harness": "omp",
            "harness_version": "19.4.0",
            "model": "openai-codex/" + self.model,
            "effort": self.thinking,
            "runtime": {
                k: f"{k}: worker-runtime/pixi.lock sha256:{self.runtime_lock_sha}"
                for k in profiles
            },
            "tool_policy": (
                f"isolated native RPC; ro-bind inputs/skills, rw output; "
                f"parallel={self.parallel}; runner sha256:{policy_sha}"
            ),
            "billing_route": self.sender.route.name,
        }
        self.manifest = study.plan(
            self.run,
            identity,
            self.seed,
            repeats=self.repeats,
            tasks=selected_tasks,
            compare=(self.previous, self.candidate),
            purpose=self.purpose,
            outcomes_mode=True,
            deadline_seconds=self.deadline_seconds,
        )
        self.manifest_sha = sha(self.run / "manifest.json")
        print(
            f"FROZEN {self.asset} {len(self.manifest['slots'])} slots "
            f"purpose={self.purpose} sha={self.manifest_sha[:12]}",
            flush=True,
        )

    async def preflight(self, slot: dict, work: Path, rpc: Rpc):
        await rpc.request("set_host_tools", tools=TOOLS)
        state = await rpc.request("get_state")
        m = state["model"]
        require(
            (m["provider"], m["id"], state["thinkingLevel"])
            == ("openai-codex", self.model, self.thinking),
            "wrong effective model or effort",
        )
        require(
            {t["name"] for t in state["dumpTools"]} == set(TOOL_NAMES),
            "unexpected active RPC tools",
        )
        text = "\n".join(state["systemPrompt"])
        entries = catalog(text)
        names = [
            name
            for row in entries
            if (match := re.match(r"^- ([^: ]+):", row)) and (name := match[1])
        ]
        expected = sorted(exposure.SKILLS) if slot["arm"] != "control" else []
        require(sorted(names) == expected, "effective skill inventory mismatch")
        exposure_sha = exposure.exposure_digest(work, "omp")
        require(
            exposure_sha == revisions.expected_exposure(self.manifest, slot["arm"]),
            "skill tree changed",
        )
        _, fixture = study.current_case(self.manifest, slot)
        actual = study.fixture_id({f: (work / f).read_bytes() for f in fixture})
        require(
            actual == slot["fixture_sha256"], "worker fixture does not match assignment"
        )
        profile = outcomes.outcome_profiles()[slot["task"]]
        prefix = self.runtime_dir / ".pixi/envs" / profile
        rc, output = await run_worker(
            prefix, work, ["/opt/runtime/bin/python", "-I", "-c", PROBE], timeout=60
        )
        require(
            rc == 0 and output.strip() == EXPECTED_PYMC[profile],
            f"worker sandbox or ro-mount probe failed: rc={rc} out={output.strip()!r}",
        )
        for name in expected or ["prior-elicitation"]:
            rc, contents = await run_worker(
                prefix,
                work,
                ["/opt/runtime/bin/python", "-I", "-c", READER, "skill://" + name],
                timeout=30,
            )
            if expected:
                source = work / ".omp/skills" / name / "SKILL.md"
                require(
                    rc == 0 and contents.encode() == source.read_bytes(),
                    "resolved skill differs from staged origin",
                )
            else:
                require(rc != 0, "control can resolve a skill")
        return (
            prefix,
            state["sessionId"],
            {
                "identity": {**self.manifest["identity"], "runtime": slot["runtime"]},
                "discovered_skills": sorted(names),
                "cards_sha256": cards_sha(text),
                "exposure_sha256": exposure_sha,
                "resolved_exposure_sha256": exposure_sha,
                "resolved_staged_origins": True,
                "fixture_sha256": actual,
                "first_message_sha256": study.digest(
                    study.first_message(self.run, slot["id"])
                ),
                "isolated_worker": True,
                "readonly_inputs_and_skills": True,
                "no_hooks_commands_or_subagents": True,
                "authorized_route": self.sender.route.name,
            },
        )

    @contextmanager
    def material(self, slot: dict, dest: Path):
        with tempfile.TemporaryDirectory(dir=self.scratch) as root_str:
            root = Path(root_str)
            work = root / "work"
            study.export(self.run, slot["id"], work)
            gateway = Gateway(self, slot, dest)
            sock = root / "bridge.sock"
            try:
                with gateway.serve(sock):
                    yield work, gateway, sock
            finally:
                outcomes.cleanup_workspace(work)

    @staticmethod
    def _transfer_output(
        work_output: Path, dest_output: Path, specs: tuple[outcomes.ArtifactSpec, ...]
    ) -> Path:
        import io
        import zipfile

        dest_output.mkdir(mode=0o700, exist_ok=True)
        payloads, meta, _ = outcomes.collect_artifacts(work_output, specs)
        for spec in specs:
            info = meta.get(spec.name, {})
            status = info.get("status")
            target = dest_output / spec.name
            if status == "present" and spec.name in payloads:
                if spec.kind == "dir":
                    target.mkdir(mode=0o700, exist_ok=True)
                    with zipfile.ZipFile(io.BytesIO(payloads[spec.name]), "r") as zf:
                        for member in zf.infolist():
                            rel = Path(member.filename)
                            if rel.is_absolute() or ".." in rel.parts:
                                continue
                            out_path = target / rel
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            out_path.write_bytes(zf.read(member))
                else:
                    target.write_bytes(payloads[spec.name])
            elif status == "oversize":
                with target.open("xb") as f:
                    f.truncate(spec.max_bytes + 1)
            elif status == "unsafe_file":
                target.mkdir()
        return dest_output

    async def slot(self, slot: dict, *, cold: bool = False):
        sid = slot["id"]
        dest = self.asset / ("qualification" if cold else "attempts") / sid
        dest.mkdir(parents=True, mode=0o700)
        with self.material(slot, dest) as (work, gateway, sock):
            process = await open_harness(
                work,
                dest,
                sock,
                model="openai-codex/" + self.model,
                thinking=self.thinking,
            )
            status = "infrastructure"
            begin = None
            diagnostic = ""
            prefix = None
            try:
                rpc = Rpc(process)
                async with asyncio.timeout(120):
                    prefix, session, evidence = await self.preflight(slot, work, rpc)
                require(
                    not gateway.event_file.exists(),
                    "cold harness tried provider activity",
                )
                if cold:
                    study.save(dest / "preflight.json", evidence)
                    return evidence["cards_sha256"]
                evidence.update(
                    preflight_reference=str(
                        dest.relative_to(self.asset) / "preflight.json"
                    ),
                    handoff_qualification_sha256=self.receipt_sha,
                    native_session=session,
                )
                study.save(dest / "preflight.json", evidence)
                study.start(self.run, sid, evidence)
                gateway.reservation = sha(self.run / f"{sid}.start.json")
                gateway.session = session
                gateway.cards = evidence["cards_sha256"]
                seconds = self.manifest["deadline_seconds"]
                gateway.deadline = gate.elapsed_ns() + seconds * 1_000_000_000
                begin = time.monotonic()
                print(
                    f"START {sid} {slot['task']} [{slot.get('regime', '')}] {slot['arm']}",
                    flush=True,
                )
                async with asyncio.timeout(seconds):
                    status, diagnostic = await self.engage(
                        rpc, slot, dest, prefix, work, gateway
                    )
            except TimeoutError:
                if cold or begin is None:
                    raise
                status = (
                    "timeout"
                    if begin is not None and not gateway.failed
                    else "infrastructure"
                )
                diagnostic = "deadline expired"
            except Exception as exc:
                if cold or begin is None:
                    raise
                diagnostic = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                await close_harness(process)

            elapsed = time.monotonic() - begin
            if gateway.failed or gateway.accepted == 0:
                status = "infrastructure"
            study.save(
                dest / "execution.json",
                {
                    "status": status,
                    "seconds": elapsed,
                    "diagnostic": diagnostic,
                    "requests": gateway.accepted,
                },
            )
            sub_dir = None
            if status == "submitted":
                case, _ = study.current_case(self.manifest, slot)
                sub_dir = self._transfer_output(
                    work / "output", dest / "output", case.artifact_specs
                )
            worker_py = str(prefix / "bin/python") if prefix is not None else None
            result = await asyncio.to_thread(
                study.finish,
                self.run,
                sid,
                status,
                elapsed,
                str(dest.relative_to(self.asset) / "execution.json"),
                submission_dir=sub_dir,
                worker_python=worker_py,
            )
            m = result.get("metrics", {})
            crps_str = (
                f" crps={m['overall_crps']:.3f}"
                if isinstance(m.get("overall_crps"), (int, float))
                else ""
            )
            print(
                f"RESULT {sid} {slot['task']} [{slot.get('regime', '')}] "
                f"{slot['arm']:9s} pass={str(result['pass']):5s} "
                f"reason={result['reason']}{crps_str} "
                f"reqs={gateway.accepted} t={elapsed:.1f}s {diagnostic}",
                flush=True,
            )
            return status

    async def engage(
        self,
        rpc: Rpc,
        slot: dict,
        dest: Path,
        prefix: Path,
        work: Path,
        gateway: Gateway,
    ) -> tuple[str, str]:
        await rpc.send(
            id="assigned",
            type="prompt",
            message=study.first_message(self.run, slot["id"]).decode(),
        )
        assistants = []
        with (dest / "rpc.jsonl").open("x", encoding="utf-8") as log:
            while True:
                row = await rpc.get()
                kind = row.get("type")
                if kind in ("host_tool_call", "message_end", "prompt_result"):
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                if kind == "host_tool_call":
                    name, args = row["toolName"], row["arguments"]
                    require(name in TOOL_NAMES, "unapproved tool")
                    cmd = (
                        ["/bin/bash", "--noprofile", "--norc", "-c", args["command"]]
                        if name == "worker_shell"
                        else [
                            "/opt/runtime/bin/python",
                            "-I",
                            "-c",
                            READER,
                            args["path"],
                        ]
                    )
                    try:
                        rc, text = await run_worker(
                            prefix,
                            work,
                            cmd,
                            timeout=WORKER_SHELL_TIMEOUT
                            if name == "worker_shell"
                            else 60,
                        )
                    except TimeoutError:
                        rc, text = 124, "Worker command timed out"
                    max_chars = (
                        MAX_SHELL_OUTPUT_CHARS
                        if name == "worker_shell"
                        else MAX_READ_OUTPUT_CHARS
                    )
                    text = (
                        bound_tool_text(sanitize_tool_text(text), max_chars=max_chars)
                        or "(no output)"
                    )
                    gateway.outputs.append(text)
                    await rpc.send(
                        type="host_tool_result",
                        id=row["id"],
                        isError=bool(rc),
                        result={"content": [{"type": "text", "text": text}]},
                    )
                elif (
                    kind == "message_end"
                    and row.get("message", {}).get("role") == "assistant"
                ):
                    m = row["message"]
                    assistants.append(
                        (m.get("provider"), m.get("model"), m.get("stopReason"))
                    )
                elif kind == "prompt_result" and row.get("id") == "assigned":
                    if (
                        row.get("status") == "completed"
                        and row.get("agentInvoked")
                        and assistants
                        and all(
                            a[:2] == ("openai-codex", self.model) for a in assistants
                        )
                        and all(a[2] not in ("error", "aborted") for a in assistants)
                    ):
                        return "submitted", ""
                    message = (row.get("error") or {}).get(
                        "message", "native prompt did not complete"
                    )
                    return "infrastructure", message[:300]
                elif (
                    kind == "response"
                    and row.get("id") == "assigned"
                    and not row.get("success")
                ):
                    return "infrastructure", "native RPC rejected assigned prompt"

    async def operate(self) -> dict:
        self.freeze()
        slots = self.manifest["slots"]
        samples = {s["arm"]: s for s in slots[:3]}
        hashes = await asyncio.gather(
            *(self.slot(s, cold=True) for s in samples.values())
        )
        cards = dict(zip(samples, hashes, strict=True))
        receipt = {
            "decision": "approved",
            "manifest_sha256": self.manifest_sha,
            "purpose_ledger": True,
            "zero_auxiliary_requests": True,
            "accounting_reference": "one durable dispatch claim per authorized native POST",
            "protected_route_reference": (
                self.sender.route.endpoint + " via exact-byte pinned HTTPS sender"
            ),
            "owner_authorization_reference": (
                "Direct user authorization to run Protocol 5 outcomes-v3.1 campaign"
            ),
            "card_policy_reference": (
                "cold native discovery, kernel read-only inputs/skills probe, and "
                "exact wire cards checked against pinned arms"
            ),
            "expected_cards_sha256": cards,
            "billing_policy": "operator-authorized",
            "authorized_route": self.sender.route.name,
            "execution_order": "parallel-matched-cases",
        }
        path = self.run / "handoff-qualification.json"
        study.save(path, receipt)
        self.receipt_sha = sha(path)
        print(
            "QUALIFIED native control/previous/candidate with ro-bind probe; "
            "starting measured slots",
            flush=True,
        )
        # Smoke-check the first slot sequentially before fanning out matched pairs
        first_status = await self.slot(slots[0])
        if first_status not in ("submitted", "timeout"):
            raise RuntimeError(
                f"first measured slot ended with {first_status}; refusing to propagate runner failure"
            )
        batches = [
            list(g) for _, g in itertools.groupby(slots[1:], key=lambda s: s["pair"])
        ]
        queue: asyncio.Queue[list[dict]] = asyncio.Queue()
        for batch in batches:
            queue.put_nowait(batch)

        async def execute():
            while not queue.empty():
                batch = queue.get_nowait()
                for s in batch:
                    await self.slot(s)

        async with asyncio.TaskGroup() as group:
            for _ in range(min(self.parallel, max(1, len(batches)))):
                group.create_task(execute())
        report = study.report(self.run)
        study.save(self.asset / "report.json", report)
        print(f"COMPLETE {self.asset / 'report.json'}", flush=True)
        return report


async def _main() -> None:
    ap = argparse.ArgumentParser(
        description="Run a hardened Protocol 5 (outcomes-v3.1) live benchmark campaign."
    )
    ap.add_argument(
        "asset", type=Path, help="new output directory for campaign evidence"
    )
    ap.add_argument("--runtime-dir", type=Path, default=study.REPO / "worker-runtime")
    ap.add_argument("--previous", default=DEFAULT_PREVIOUS)
    ap.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--seed", type=int)
    ap.add_argument(
        "--purpose", choices=("regression", "held-out"), default="regression"
    )
    ap.add_argument("--deadline", type=int, default=DEFAULT_DEADLINE_SECONDS)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--thinking", default=DEFAULT_THINKING)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="pymc-outcomes-live-") as temp:
        await OutcomesCampaign(
            args.asset,
            Path(temp),
            runtime_dir=args.runtime_dir,
            previous=args.previous,
            candidate=args.candidate,
            tasks=args.tasks,
            repeats=args.repeats,
            seed=args.seed,
            purpose=args.purpose,
            deadline_seconds=args.deadline,
            parallel=args.parallel,
            model=args.model,
            thinking=args.thinking,
        ).operate()


if __name__ == "__main__":
    os.umask(0o077)
    asyncio.run(_main())
