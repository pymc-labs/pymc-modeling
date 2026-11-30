"""Trusted, offline controller. Participant code never runs in this process."""

import fcntl
import hashlib
import json
import math
import os
import random
import stat
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .catalog import PILOT, TASKS
from .exposure import HARNESSES, RUNTIME_PROFILES, stage

REPO = Path(__file__).resolve().parents[1]
ARMS = ("control", "skills")
MAX_ANSWER = 1024 * 1024
IDENTITY = {
    "harness",
    "harness_version",
    "model",
    "runtime",
    "tool_policy",
    "billing_route",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, ensure_ascii=False
    ).encode()


def save(path, value):
    """Create-once record: a crash must not silently consume or replace evidence."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(encoded(value) + b"\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()


def reject_constant(s):
    raise ValueError(f"invalid JSON number: {s}")


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return obj


def finite_float(s):
    x = float(s)
    if not math.isfinite(x):
        raise ValueError("nonfinite JSON number")
    return x


def decode(data):
    return json.loads(
        data,
        object_pairs_hook=unique,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def load(path):
    return decode(path.read_bytes())


def tree_id(paths, root):
    entries = []
    for p in sorted(paths):
        if p.resolve() != p:
            raise ValueError(f"refusing symlink in benchmark source: {p}")
        entries.append(
            (
                p.relative_to(root).as_posix(),
                bool(p.stat().st_mode & 0o111),
                digest(p.read_bytes()),
            )
        )
    return digest(encoded(entries))


def revision():
    # Bind actual bytes, not just a branch name or the last committed version.
    code = [
        p
        for p in (REPO / "benchmark").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and not p.suffix == ".pyc"
    ]
    skills = [
        p
        for p in REPO.glob("plugins/*/skills/*/**/*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ]
    return {
        "assessor_sha256": tree_id(code, REPO),
        "skills_sha256": tree_id(skills, REPO),
        "catalog_sha256": digest(
            (REPO / ".claude-plugin/marketplace.json").read_bytes()
        ),
        "controller_python": sys.version.split()[0],
    }


def casefiles(case):
    files = {"TASK.md": (case.prompt.rstrip() + "\n").encode()}
    for name, content in case.inputs.items():
        path = Path(name)
        if (
            path.is_absolute()
            or not path.parts
            or any(part.startswith(".") for part in path.parts)
            or name in {"TASK.md", "answer.json"}
        ):
            raise ValueError(f"invalid fixture path: {name}")
        files[name] = content
    return files


def fixture_id(files):
    return digest(encoded({name: digest(content) for name, content in files.items()}))


def external(path):
    path = path.resolve()
    if path.is_relative_to(REPO) or REPO.is_relative_to(path):
        raise ValueError("use a new directory outside the checkout")
    return path


def plan(run, identity, seed, repeats=1, tasks=None, pilot=False):
    def named(value):
        return isinstance(value, str) and bool(value.strip())

    if (
        not isinstance(identity, dict)
        or set(identity) != IDENTITY
        or not all(named(identity[k]) for k in IDENTITY - {"runtime"})
        or identity["harness"] not in HARNESSES
    ):
        raise ValueError(
            f"expected pinned identity fields {sorted(IDENTITY)} and a supported harness"
        )
    tasks = list((PILOT if pilot else sorted(TASKS)) if tasks is None else tasks)
    if (
        repeats < 1
        or not tasks
        or len(set(tasks)) != len(tasks)
        or not set(tasks) <= TASKS.keys()
    ):
        raise ValueError("invalid task selection or repeat count")
    if pilot and (tuple(tasks) != PILOT or repeats != 1):
        raise ValueError("pilot fixes two workflows, one pair each")
    runtimes = identity["runtime"]
    profiles = {RUNTIME_PROFILES[task] for task in tasks}
    if not named(runtimes) and not (
        isinstance(runtimes, dict)
        and runtimes.keys() == profiles
        and all(named(v) for v in runtimes.values())
    ):
        raise ValueError(
            f"pin a common runtime or a runtime for each profile: {sorted(profiles)}"
        )
    rng = random.Random(seed)
    order = list(range(len(tasks) * repeats))
    rng.shuffle(order)
    offset = rng.randrange(2)
    slots = []
    for n, index in enumerate(order):
        task = tasks[index % len(tasks)]
        fixture_seed = rng.getrandbits(63)
        pair = f"p{n + 1:04d}"
        pinned = fixture_id(casefiles(TASKS[task](fixture_seed)))
        runtime = (
            runtimes[RUNTIME_PROFILES[task]] if isinstance(runtimes, dict) else runtimes
        )
        arms = ARMS if (n + offset) % 2 == 0 else tuple(reversed(ARMS))
        for arm in arms:
            slots.append(
                {
                    "id": f"s{len(slots) + 1:04d}",
                    "pair": pair,
                    "task": task,
                    "seed": fixture_seed,
                    "fixture_sha256": pinned,
                    "runtime": runtime,
                    "arm": arm,
                }
            )
    run = external(run)
    manifest = {
        "protocol": 1,
        "pilot": pilot,
        "deadline_seconds": 900,
        "seed": seed,
        "identity": identity,
        "revision": revision(),
        "slots": slots,
    }
    run.mkdir(mode=0o700)
    save(run / "manifest.json", manifest)
    return manifest


def lookup(run, slot_id):
    manifest = load(run / "manifest.json")
    for slot in manifest["slots"]:
        if slot["id"] == slot_id:
            return manifest, slot
    raise ValueError(f"unknown slot {slot_id}")


def current_case(manifest, slot):
    if manifest["revision"] != revision():
        raise ValueError("controller, catalog or skills differ from assignment")
    case = TASKS[slot["task"]](slot["seed"])
    files = casefiles(case)
    if fixture_id(files) != slot["fixture_sha256"]:
        raise ValueError("fixture differs from assignment")
    return case, files


def export(run, slot_id, dest):
    manifest, slot = lookup(run, slot_id)
    _, files = current_case(manifest, slot)
    dest = external(dest)
    if dest.is_relative_to(run.resolve()) or run.resolve().is_relative_to(dest):
        raise ValueError("keep worker material separate from assessor records")
    dest.mkdir(mode=0o700)
    stage(dest, REPO, manifest["identity"]["harness"], slot["arm"] == "skills")
    for name, data in files.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


@contextmanager
def slot_transition(run, slot_id):
    # The trusted POSIX controller keeps lock files for the life of the run.
    with (run / f"{slot_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def start(run, slot_id, evidence):
    manifest, slot = lookup(run, slot_id)
    current_case(manifest, slot)
    expected = sorted(TASKS) if slot["arm"] == "skills" else []
    observed_identity = {**manifest["identity"], "runtime": slot["runtime"]}
    if (
        evidence.get("identity") != observed_identity
        or evidence.get("discovered_skills") != expected
        or not all(
            evidence.get(k) is True
            for k in (
                "subscription_only",
                "isolated_worker",
                "no_hooks_commands_or_subagents",
            )
        )
        or not isinstance(evidence.get("preflight_reference"), str)
        or not evidence["preflight_reference"].strip()
    ):
        raise ValueError(
            "no start: require matched identity, effective inventory, subscription-only confirmation, isolation and retained preflight evidence"
        )
    for earlier in manifest["slots"]:
        if earlier == slot:
            break
        if not (run / (earlier["id"] + ".result.json")).exists():
            raise ValueError("finish or mark unavailable earlier scheduled slot first")
    with slot_transition(run, slot_id):
        if (run / f"{slot_id}.result.json").exists():
            raise ValueError("slot already closed")
        save(run / f"{slot_id}.start.json", evidence)


def score_file(path, case):
    # Only the operator-selected regular answer file crosses the trust boundary.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return False, "missing", None
    except OSError as e:
        raise ValueError("intake requires a regular nonsymlink file") from e
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError("intake requires a regular nonsymlink file")
        raw = f.read(MAX_ANSWER + 1)
    if len(raw) > MAX_ANSWER:
        return False, "oversize", None
    try:
        obj = decode(raw)
        if not isinstance(obj, dict):
            raise ValueError("not an answer object")
        passed = case.grade(obj)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        RecursionError,
    ):
        return False, "invalid", digest(raw)
    return bool(passed), "graded", digest(raw)


def finish(run, slot_id, status, seconds, reference, answer=None):
    manifest, slot = lookup(run, slot_id)
    if (
        not isinstance(reference, str)
        or not reference.strip()
        or not math.isfinite(seconds)
        or seconds < 0
    ):
        raise ValueError("retain a run evidence reference and finite elapsed seconds")
    if status not in {
        "submitted",
        "timeout",
        "agent_error",
        "infrastructure",
        "unavailable",
    }:
        raise ValueError("unknown slot outcome")
    if (answer is not None) != (status == "submitted"):
        raise ValueError("only submitted status takes an answer file (may be missing)")
    case, _ = current_case(manifest, slot)
    passed, reason, sha = None, status, None
    if status not in {"infrastructure", "unavailable"}:
        if seconds > manifest["deadline_seconds"] or status == "timeout":
            passed, reason = False, "timeout"
        elif status == "submitted":
            passed, reason, sha = score_file(answer, case)
        else:
            passed = False
    result = {
        "slot": slot_id,
        "pass": passed,
        "reason": reason,
        "seconds": seconds,
        "reference": reference,
        "answer_sha256": sha,
    }
    with slot_transition(run, slot_id):
        started = (run / f"{slot_id}.start.json").exists()
        if status == "unavailable" and started:
            raise ValueError("cannot mark a reserved slot unavailable before launch")
        if not started and status != "unavailable":
            raise ValueError("an eligible attempt must be reserved before launch")
        save(run / f"{slot_id}.result.json", result)
    return result


def report(run):
    m = load(run / "manifest.json")
    by_task, statuses = {}, Counter()
    for s in m["slots"]:
        record = run / f"{s['id']}.result.json"
        if record.exists():
            r = load(record)
        else:
            r = {
                "pass": None,
                "reason": "reserved_unresolved"
                if (run / f"{s['id']}.start.json").exists()
                else "unstarted",
            }
        statuses[r["reason"]] += 1
        by_task.setdefault(s["task"], {}).setdefault(s["pair"], {})[s["arm"]] = r
    rows = {}
    for task, pairs in by_task.items():
        n = len(pairs)
        wins = losses = ties = lower = upper = 0
        for pair in pairs.values():
            a, b = pair["skills"]["pass"], pair["control"]["pass"]
            if a is not None and b is not None:
                wins += a > b
                losses += a < b
                ties += a == b
            lower += (0 if a is None else a) - (1 if b is None else b)
            upper += (1 if a is None else a) - (0 if b is None else b)
        known = wins + losses + ties
        rows[task] = {
            "assigned_pairs": n,
            "known_pairs": known,
            "skills_wins": wins,
            "control_wins": losses,
            "ties": ties,
            "known_pair_difference": (wins - losses) / known if known else None,
            "assigned_difference_bounds": [lower / n, upper / n],
            "arms": {
                arm: dict(
                    Counter(
                        "unknown"
                        if p[arm]["pass"] is None
                        else "pass"
                        if p[arm]["pass"]
                        else "fail"
                        for p in pairs.values()
                    )
                )
                for arm in ARMS
            },
            "reasons_by_arm": {
                arm: dict(Counter(p[arm]["reason"] for p in pairs.values()))
                for arm in ARMS
            },
        }
    return {
        "identity": m["identity"],
        "revision": m["revision"],
        "pilot": m["pilot"],
        "tasks": rows,
        "slot_status_counts": dict(statuses),
        "interpretation": "Descriptive, task-specific paired success differences. Bounds reflect missing outcomes, not sampling uncertainty. One pair per task cannot estimate repeatability. No population lift or cross-harness claim.",
    }
