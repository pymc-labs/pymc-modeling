"""Trusted, offline controller. Participant code never runs in this process."""

import fcntl
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from . import content_results, handoff, outcomes, revisions, supplied
from .catalog import PILOT, TASKS
from .exposure import HARNESSES, RUNTIME_PROFILES, SKILLS, stage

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


def revision(comparison=False):
    # Bind actual bytes, not just a branch name or the last committed version.
    code = [
        p
        for p in (REPO / "benchmark").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and not p.suffix == ".pyc"
    ]
    assessor = {
        "assessor_sha256": tree_id(code, REPO),
        "controller_python": sys.version.split()[0],
    }
    if comparison:
        return {
            **assessor,
            "assessor_environment": revisions.assessor_environment(),
            "assessor_lock_sha256": digest((REPO / "pixi.lock").read_bytes()),
        }
    skills = [
        p
        for p in REPO.glob("plugins/*/skills/*/**/*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ]
    return {
        **assessor,
        "skills_sha256": tree_id(skills, REPO),
        "catalog_sha256": digest(
            (REPO / ".claude-plugin/marketplace.json").read_bytes()
        ),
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


def _legacy_schedule(seed, tasks, repeats):
    rng = random.Random(seed)
    order = list(range(len(tasks) * repeats))
    rng.shuffle(order)
    offset = rng.randrange(2)
    for n, index in enumerate(order):
        yield (
            tasks[index % len(tasks)],
            rng.getrandbits(63),
            (ARMS if (n + offset) % 2 == 0 else tuple(reversed(ARMS))),
        )


def _message_material(slot):
    message, refs = supplied.materials(REPO, slot["task"], slot["arm"])
    if (
        digest(message) != slot["first_message_sha256"]
        or fixture_id(refs) != slot["references_sha256"]
    ):
        raise ValueError("supplied content differs from assignment")
    return message, refs


def first_message(run, slot_id):
    manifest, slot = lookup(run, slot_id)
    if manifest["protocol"] in (revisions.PROTOCOL, outcomes.PROTOCOL):
        return manifest["request"].encode()
    if manifest["protocol"] != 3:
        raise ValueError(
            "only supplied, revision, or outcome studies freeze the first message"
        )
    return _message_material(slot)[0]


def plan(
    run,
    identity,
    seed,
    repeats=None,
    tasks=None,
    pilot=False,
    handoff_mode=False,
    supplied_mode=False,
    *,
    compare=None,
    purpose=None,
    outcomes_mode=False,
    deadline_seconds=None,
):
    def named(value):
        return isinstance(value, str) and bool(value.strip())

    comparison = compare is not None
    if outcomes_mode and not comparison:
        raise ValueError("outcomes study requires --compare PREVIOUS CANDIDATE")
    if deadline_seconds is not None:
        if not outcomes_mode:
            raise ValueError(
                "custom deadline_seconds is supported only for outcomes studies"
            )
        if not isinstance(deadline_seconds, int) or deadline_seconds < 60:
            raise ValueError("deadline_seconds must be an integer >= 60")
    identity_fields = IDENTITY | {"effort"} if comparison else IDENTITY
    if comparison:
        if pilot or handoff_mode or supplied_mode:
            raise ValueError(
                "revision comparison cannot be combined with historical modes"
            )
        if len(compare) != 2 or not all(named(ref) for ref in compare):
            raise ValueError("provide previous and candidate Git revisions")
        if purpose is None:
            purpose = "regression"
        elif purpose not in ("regression", "held-out"):
            raise ValueError("revision purpose must be regression or held-out")
        if purpose == "held-out" and not all(
            revisions.is_commit_id(ref) for ref in compare
        ):
            raise ValueError(
                "held-out studies require previously pinned full commit IDs"
            )
        if repeats is None:
            repeats = 4 if outcomes_mode else 6
    elif purpose is not None:
        raise ValueError("purpose applies only to a revision comparison")

    if (
        not isinstance(identity, dict)
        or set(identity) != identity_fields
        or not all(named(identity[k]) for k in identity_fields - {"runtime"})
        or identity["harness"] not in HARNESSES
    ):
        raise ValueError(
            f"expected pinned identity fields {sorted(identity_fields)} and a supported harness"
        )
    if supplied_mode:
        if pilot or handoff_mode or tasks is not None or repeats is not None:
            raise ValueError(
                "supplied-instructions study fixes two workflows, six pairs each"
            )
        if identity["harness"] != "omp":
            raise ValueError(
                "supplied-instructions study requires the approved subscription harness"
            )
        tasks, repeats = list(handoff.MODULES), 6
    elif handoff_mode:
        if (
            pilot
            or seed != 0
            or repeats not in (None, 3)
            or (tasks is not None and tuple(tasks) != tuple(handoff.MODULES))
        ):
            raise ValueError("handoff-v1 fixes seed 0, two workflows, three pairs each")
        tasks, repeats = list(handoff.MODULES), 3
    elif repeats is None:
        repeats = 1
    task_registry = outcomes.outcome_tasks() if outcomes_mode else TASKS
    profile_map = outcomes.outcome_profiles() if outcomes_mode else RUNTIME_PROFILES
    tasks = list(
        (PILOT if pilot else sorted(task_registry)) if tasks is None else tasks
    )
    if (
        repeats < 1
        or not tasks
        or len(set(tasks)) != len(tasks)
        or not set(tasks) <= task_registry.keys()
    ):
        raise ValueError("invalid task selection or repeat count")
    if pilot and (tuple(tasks) != PILOT or repeats != 1):
        raise ValueError("pilot fixes two workflows, one pair each")
    runtimes = identity["runtime"]
    profiles = {profile_map[task] for task in tasks}
    if not named(runtimes) and not (
        isinstance(runtimes, dict)
        and runtimes.keys() == profiles
        and all(named(v) for v in runtimes.values())
    ):
        raise ValueError(
            f"pin a common runtime or a runtime for each profile: {sorted(profiles)}"
        )
    if outcomes_mode:
        schedule = outcomes.schedule(seed, tasks, repeats)
    elif comparison:
        schedule = revisions.schedule(seed, tasks, repeats)
    elif supplied_mode:
        schedule = supplied.schedule(seed)
    else:
        schedule = _legacy_schedule(seed, tasks, repeats)
    slots = []
    for n, (task, fixture_seed, arms) in enumerate(schedule):
        pair = f"p{n + 1:04d}"
        case = task_registry[task](fixture_seed)
        files = outcomes.casefiles(case) if outcomes_mode else casefiles(case)
        metadata = {}
        if outcomes_mode:
            metadata["regime"] = case.regime
            metadata["task_version"] = case.task_version
        elif handoff_mode or supplied_mode or (comparison and task in handoff.MODULES):
            handoff.materials(files, task, case)
            metadata["handoff_applicable"] = handoff.applicable(task, case)
        pinned = fixture_id(files)
        runtime = (
            runtimes[profile_map[task]] if isinstance(runtimes, dict) else runtimes
        )
        for arm in arms:
            if supplied_mode:
                message, refs = supplied.materials(REPO, task, arm)
                metadata.update(
                    first_message_sha256=digest(message),
                    references_sha256=fixture_id(refs),
                )
            slots.append(
                {
                    "id": f"s{len(slots) + 1:04d}",
                    "pair": pair,
                    "task": task,
                    "seed": fixture_seed,
                    "fixture_sha256": pinned,
                    "runtime": runtime,
                    "arm": arm,
                    **metadata,
                }
            )
    run = external(run)
    manifest = {
        "protocol": outcomes.PROTOCOL
        if outcomes_mode
        else revisions.PROTOCOL
        if comparison
        else 3
        if supplied_mode
        else 2
        if handoff_mode
        else 1,
        "pilot": pilot,
        "deadline_seconds": (
            deadline_seconds
            if deadline_seconds is not None
            else outcomes.DEFAULT_DEADLINE_SECONDS
            if outcomes_mode
            else 900
        ),
        "seed": seed,
        "identity": identity,
        "revision": revision(comparison),
        "slots": slots,
    }
    if outcomes_mode:
        manifest["protocol_version"] = outcomes.PROTOCOL_VERSION
    if comparison:
        with tempfile.TemporaryDirectory(
            prefix=".skill-snapshots-", dir=run.parent
        ) as tmp:
            roots = {arm: Path(tmp) / arm for arm in revisions.ARMS[1:]}
            snapshots = {
                arm: revisions.snapshot(REPO, ref, root)
                for (arm, root), ref in zip(roots.items(), compare, strict=True)
            }
            if purpose == "held-out" and any(
                snapshots[arm]["commit"] != ref
                for arm, ref in zip(roots, compare, strict=True)
            ):
                raise ValueError(
                    "held-out revision did not resolve to the pinned commit ID"
                )
            if (
                snapshots["previous"]["exposure_sha256"]
                == snapshots["candidate"]["exposure_sha256"]
            ):
                raise ValueError("previous and candidate have identical skill exposure")
            manifest.update(
                skill_revisions=snapshots,
                purpose=purpose,
                request=outcomes.REQUEST if outcomes_mode else revisions.REQUEST,
            )
            run.mkdir(mode=0o700)
            for arm, root in roots.items():
                root.rename(run / arm)
    else:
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
    is_outcome = manifest["protocol"] == outcomes.PROTOCOL
    comparison = manifest["protocol"] in (revisions.PROTOCOL, outcomes.PROTOCOL)
    if manifest["revision"] != revision(comparison):
        raise ValueError(
            "controller, catalog, skills or assessor environment differ from assignment"
        )
    if is_outcome:
        case = outcomes.outcome_tasks()[slot["task"]](slot["seed"])
        files = outcomes.casefiles(case)
        if fixture_id(files) != slot["fixture_sha256"]:
            raise ValueError("fixture differs from assignment")
        return case, files
    case = TASKS[slot["task"]](slot["seed"])
    files = casefiles(case)
    if "handoff_applicable" in slot:
        handoff.materials(files, slot["task"], case)
    if fixture_id(files) != slot["fixture_sha256"]:
        raise ValueError("fixture differs from assignment")
    return case, files


def export(run, slot_id, dest):
    manifest, slot = lookup(run, slot_id)
    _, files = current_case(manifest, slot)
    dest = external(dest)
    if dest.is_relative_to(run.resolve()) or run.resolve().is_relative_to(dest):
        raise ValueError("keep worker material separate from assessor records")
    harness, arm = manifest["identity"]["harness"], slot["arm"]
    if manifest["protocol"] == outcomes.PROTOCOL:
        source = run / ("previous" if arm == "control" else arm)
        return outcomes.export_workspace(
            dest,
            files,
            harness=harness,
            arm=arm,
            skill_source=source,
            expected_sha256=revisions.expected_exposure(manifest, arm),
        )
    dest.mkdir(mode=0o700)
    direct = manifest["protocol"] == 3
    if manifest["protocol"] == revisions.PROTOCOL:
        source = run / ("previous" if arm == "control" else arm)
        stage(
            dest,
            source,
            harness,
            arm != "control",
            expected_sha256=revisions.expected_exposure(manifest, arm),
        )
    else:
        stage(dest, REPO, harness, not direct and arm == "skills")
    if direct:
        _, refs = _message_material(slot)
        files.update(refs)
    for name, data in files.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    return None


@contextmanager
def slot_transition(run, slot_id):
    # The trusted POSIX controller keeps lock files for the life of the run.
    with (run / f"{slot_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def start(run, slot_id, evidence):
    manifest, slot = lookup(run, slot_id)
    current_case(manifest, slot)
    direct = manifest["protocol"] == 3
    is_outcome = manifest["protocol"] == outcomes.PROTOCOL
    comparison = manifest["protocol"] in (revisions.PROTOCOL, outcomes.PROTOCOL)
    treated = (
        slot["arm"] != "control"
        if comparison
        else not direct and slot["arm"] == "skills"
    )
    expected = sorted(SKILLS) if treated else []
    observed_identity = {**manifest["identity"], "runtime": slot["runtime"]}
    authorized_route = False
    pair_parallel = False
    if manifest["protocol"] in (2, 3, revisions.PROTOCOL, outcomes.PROTOCOL):
        raw, error = handoff.read_submission(
            run / "handoff-qualification.json", MAX_ANSWER
        )
        decision = decode(raw) if raw is not None else None
        if (
            error
            or not isinstance(decision, dict)
            or decision.get("decision") != "approved"
            or decision.get("purpose_ledger") is not True
            or decision.get("zero_auxiliary_requests") is not True
            or decision.get("manifest_sha256")
            != digest((run / "manifest.json").read_bytes())
            or evidence.get("handoff_qualification_sha256") != digest(raw)
            or not all(
                isinstance(decision.get(k), str) and decision[k].strip()
                for k in (
                    "accounting_reference",
                    "protected_route_reference",
                    "owner_authorization_reference",
                )
            )
        ):
            raise ValueError(
                "no start: missing or unapproved route qualification for this manifest"
            )
        if comparison:
            authorized_route = decision.get("billing_policy") == "operator-authorized"
            if authorized_route and (
                decision.get("authorized_route") != observed_identity["billing_route"]
                or evidence.get("authorized_route") != decision["authorized_route"]
            ):
                raise ValueError("no start: operator-authorized route mismatch")
            pair_parallel = decision.get("execution_order") == "parallel-matched-cases"
        if direct:
            _message_material(slot)
            if (
                evidence.get("first_message_sha256") != slot["first_message_sha256"]
                or evidence.get("references_sha256") != slot["references_sha256"]
            ):
                raise ValueError(
                    "no start: observed supplied-message or references mismatch"
                )
        elif comparison:
            revisions.verify_preflight(manifest, slot, evidence, decision)
    if is_outcome and evidence.get("readonly_inputs_and_skills") is not True:
        raise ValueError(
            "no start: outcomes-v1 requires confirmed read-only inputs and skill snapshots"
        )
    if (
        evidence.get("identity") != observed_identity
        or evidence.get("discovered_skills") != expected
        or not all(
            evidence.get(k) is True
            for k in (
                "isolated_worker",
                "no_hooks_commands_or_subagents",
            )
        )
        or (not authorized_route and evidence.get("subscription_only") is not True)
        or not isinstance(evidence.get("preflight_reference"), str)
        or not evidence["preflight_reference"].strip()
    ):
        raise ValueError(
            "no start: require matched identity, effective inventory, route confirmation, isolation and retained preflight evidence"
        )
    for earlier in manifest["slots"]:
        if earlier == slot:
            break
        if pair_parallel and (earlier["task"], earlier["pair"]) != (
            slot["task"],
            slot["pair"],
        ):
            continue
        if not (run / (earlier["id"] + ".result.json")).exists():
            raise ValueError("finish or mark unavailable earlier scheduled slot first")
    with slot_transition(run, slot_id):
        if (run / f"{slot_id}.result.json").exists():
            raise ValueError("slot already closed")
        save(run / f"{slot_id}.start.json", evidence)


def _score_answer(path, case, track_selection, reader=handoff.read_submission):
    # Only the operator-selected regular answer file crosses the trust boundary.
    raw, error = reader(path, MAX_ANSWER)
    selection = "unobserved"
    if error:
        return (
            None if error == "intake_infrastructure" else False,
            error,
            None,
            selection,
        )
    try:
        obj = decode(raw)
        if not isinstance(obj, dict):
            raise ValueError("not an answer object")
        if track_selection:
            from .tracked_handoff import classify_selection

            selection = classify_selection(
                obj.get("run_id", ...), case.answer["run_id"]
            )
        passed = case.grade(obj)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        RecursionError,
    ):
        return False, "invalid", digest(raw), selection
    return bool(passed), "graded", digest(raw), selection


def score_file(path, case):
    passed, reason, sha, _ = _score_answer(path, case, False)
    if reason == "unsafe_file":
        raise ValueError("intake requires a regular nonsymlink file")
    return passed, reason, sha


def finish(
    run,
    slot_id,
    status,
    seconds,
    reference,
    answer=None,
    handoff_file=None,
    *,
    submission_dir=None,
    worker_python=None,
):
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
    if manifest["protocol"] == outcomes.PROTOCOL:
        if answer is not None or handoff_file is not None:
            raise ValueError(
                "outcomes-v1 uses --submission-dir instead of --answer/--handoff-file"
            )
        if submission_dir is not None and status != "submitted":
            raise ValueError("only submitted status takes a submission directory")
        case, _ = current_case(manifest, slot)
        if status in {"infrastructure", "unavailable"}:
            result = {
                "slot": slot_id,
                "pass": None,
                "reason": status,
                "seconds": seconds,
                "reference": reference,
                "task_version": case.task_version,
                "regime": case.regime,
                "artifacts": {},
                "components": {},
                "metrics": {},
                "workflow": {},
            }
        elif seconds > manifest["deadline_seconds"] or status == "timeout":
            result = {
                "slot": slot_id,
                "pass": False,
                "reason": "timeout",
                "seconds": seconds,
                "reference": reference,
                "task_version": case.task_version,
                "regime": case.regime,
                "artifacts": {},
                "components": {},
                "metrics": {},
                "workflow": {},
            }
        elif status == "submitted":
            evaluated = outcomes.assess(
                slot["task"],
                slot["seed"],
                submission_dir,
                case,
                worker_python=worker_python,
            )
            result = {
                "slot": slot_id,
                "seconds": seconds,
                "reference": reference,
                **evaluated,
            }
        else:
            result = {
                "slot": slot_id,
                "pass": False,
                "reason": status,
                "seconds": seconds,
                "reference": reference,
                "task_version": case.task_version,
                "regime": case.regime,
                "artifacts": {},
                "components": {},
                "metrics": {},
                "workflow": {},
            }
        with slot_transition(run, slot_id):
            started = (run / f"{slot_id}.start.json").exists()
            if status == "unavailable" and started:
                raise ValueError(
                    "cannot mark a reserved slot unavailable before launch"
                )
            if not started and status != "unavailable":
                raise ValueError("an eligible attempt must be reserved before launch")
            save(run / f"{slot_id}.result.json", result)
        return result

    if submission_dir is not None:
        raise ValueError("submission_dir is only supported for outcomes-v1 studies")
    extended = "handoff_applicable" in slot
    comparison = manifest["protocol"] == revisions.PROTOCOL
    protected = manifest["protocol"] in (3, revisions.PROTOCOL)
    reader = handoff.observe_submission if protected else handoff.read_submission
    if handoff_file is not None and (not extended or status != "submitted"):
        raise ValueError("only a submitted handoff study slot takes a handoff file")
    if (answer is not None and status != "submitted") or (
        not extended
        and not protected
        and (answer is not None) != (status == "submitted")
    ):
        raise ValueError("only submitted status takes an answer file (may be missing)")
    case, _ = current_case(manifest, slot)
    passed, reason, sha = None, status, None
    track_selection = extended and slot["task"] == "pymc-mlflow"
    selection = "unobserved"
    if status not in {"infrastructure", "unavailable"}:
        if seconds > manifest["deadline_seconds"] or status == "timeout":
            passed, reason = False, "timeout"
        elif status == "submitted":
            if extended or protected:
                passed, reason, sha, selection = _score_answer(
                    answer, case, track_selection, reader
                )
            else:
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
    if track_selection:
        result["science_run_selection"] = selection
    if extended:
        if not slot["handoff_applicable"]:
            artifact = handoff.record(None, "not_applicable")
        elif status == "submitted" and seconds <= manifest["deadline_seconds"]:
            artifact = handoff.assess(
                slot["task"], slot["seed"], handoff_file, case, reader=reader
            )
        else:
            artifact = handoff.record(passed, reason)
        result["handoff"] = artifact
        if protected:
            absence = None
            observed = reason
            if (
                not slot["handoff_applicable"]
                and status == "submitted"
                and (not comparison or seconds <= manifest["deadline_seconds"])
            ):
                _, observed = handoff.observe_submission(handoff_file)
                absence = {"missing": True, "present": False}.get(observed)
            if comparison and not slot["handoff_applicable"]:
                result["handoff_absence"] = {"pass": absence, "reason": observed}
            result["joint"] = content_results.joint(
                result, artifact, slot["handoff_applicable"], absence
            )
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
        if "handoff_applicable" in s:
            r.setdefault(
                "handoff",
                handoff.record(
                    None, r["reason"] if s["handoff_applicable"] else "not_applicable"
                ),
            )
        if "handoff_applicable" in s and m["protocol"] in (3, revisions.PROTOCOL):
            r.setdefault("joint", {"pass": None, "reason": r["reason"]})
        if m["protocol"] == revisions.PROTOCOL and s.get("handoff_applicable") is False:
            r.setdefault("handoff_absence", {"pass": None, "reason": r["reason"]})
        by_task.setdefault(s["task"], {}).setdefault(s["pair"], {})[s["arm"]] = r

    def paired(pairs, positive="skills", negative="control"):
        n = len(pairs)
        wins = losses = both_pass = both_fail = lower = upper = 0
        for pair in pairs.values():
            a, b = pair[positive]["pass"], pair[negative]["pass"]
            if a is not None and b is not None:
                wins += a > b
                losses += a < b
                both_pass += a and b
                both_fail += not a and not b
            lower += (0 if a is None else a) - (1 if b is None else b)
            upper += (1 if a is None else a) - (0 if b is None else b)
        ties = both_pass + both_fail
        known = wins + losses + ties
        return {
            "assigned_pairs": n,
            "known_pairs": known,
            f"{positive}_wins": wins,
            f"{negative}_wins": losses,
            "ties": ties,
            "both_pass": both_pass,
            "both_fail": both_fail,
            "known_pair_difference": (wins - losses) / known if known else None,
            "assigned_difference_bounds": [lower / n, upper / n] if n else None,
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
                for arm in (negative, positive)
            },
            "reasons_by_arm": {
                arm: dict(Counter(p[arm]["reason"] for p in pairs.values()))
                for arm in (negative, positive)
            },
        }

    if m["protocol"] == outcomes.PROTOCOL:
        return {
            "protocol": m["protocol"],
            "protocol_version": m.get("protocol_version", outcomes.PROTOCOL_VERSION),
            "manifest_sha256": digest((run / "manifest.json").read_bytes()),
            "identity": m["identity"],
            "revision": m["revision"],
            "skill_revisions": m["skill_revisions"],
            "purpose": m["purpose"],
            "tasks": {
                task: outcomes.summarize(pairs, paired)
                for task, pairs in by_task.items()
            },
            "slot_status_counts": dict(statuses),
            "interpretation": (
                "Whole-release native skill exposure evaluated on realistic, generic user "
                "modeling requests targeting non-forgiving Bayesian failure modes (outcomes-v3.1). "
                "Passing requires scientific/predictive accuracy, genuine persisted inference.nc "
                "MCMC faithfulness (0 divergences, R-hat <= 1.015, ESS, MCSE/SD), and "
                "unprompted general Bayesian best practices (modern ArviZ 1.x DataTree API "
                "on PyMC 6+, prior predictive check, posterior predictive/adequacy check, "
                "and explicit seed). speed_quality scores failed runs 0.0 and scales passing "
                "runs by matched-case relative speed. Negative within-case differences favor "
                "the first arm for CRPS and Brier score; positive differences favor the first "
                "arm for pass rate, speed_quality, CRPS skill score, and tier_b_score."
            ),
        }

    if m["protocol"] == revisions.PROTOCOL:
        return {
            "protocol": m["protocol"],
            "manifest_sha256": digest((run / "manifest.json").read_bytes()),
            "identity": m["identity"],
            "revision": m["revision"],
            "skill_revisions": m["skill_revisions"],
            "purpose": m["purpose"],
            "tasks": {
                task: revisions.summarize(pairs, paired, task)
                for task, pairs in by_task.items()
            },
            "slot_status_counts": dict(statuses),
            "interpretation": (
                "Whole-release native skill exposure on these assigned cases, not individual "
                "skill effects. Contrasts are descriptive; bounds cover missing outcomes, not "
                "statistical uncertainty. One response per arm per case cannot estimate "
                "repeatability. Ties are not equivalence. Do not compare unmatched runs."
            ),
        }

    rows = {}
    for task, pairs in by_task.items():
        rows[task] = paired(pairs)
        if m["protocol"] in (2, 3):
            eligible = {
                k: {arm: p[arm]["handoff"] for arm in ARMS}
                for k, p in pairs.items()
                if p["control"]["handoff"]["reason"] != "not_applicable"
            }
            rows[task]["handoff"] = {
                **paired(eligible),
                "not_applicable_pairs": len(pairs) - len(eligible),
            }
            if task == "pymc-mlflow":
                rows[task]["science_run_selection_by_arm"] = {
                    arm: dict(
                        Counter(
                            p[arm].get("science_run_selection", "unobserved")
                            for p in pairs.values()
                        )
                    )
                    for arm in ARMS
                }
                breakdown = {arm: {} for arm in ARMS}
                for key, arm_outcomes in eligible.items():
                    for arm, artifact in arm_outcomes.items():
                        selected = pairs[key][arm].get(
                            "science_run_selection", "unobserved"
                        )
                        breakdown[arm].setdefault(selected, Counter())[
                            artifact["reason"]
                        ] += 1
                rows[task]["eligible_handoff_reasons_by_science_selection"] = breakdown
            if m["protocol"] == 3:
                rows[task].update(content_results.summarize(pairs, paired))
    return {
        "identity": m["identity"],
        "revision": m["revision"],
        "pilot": m["pilot"],
        "tasks": rows,
        "slot_status_counts": dict(statuses),
        "interpretation": (
            "Directly supplied instructions, not installed-plugin discovery. Joint differences describe these six assigned cases per workflow. Bounds reflect missing outcomes; the exact balanced randomization test concerns only the fixed-case sharp null. No population or native API claim."
            if m["protocol"] == 3
            else "Descriptive, task-specific paired success differences. Bounds reflect missing outcomes, not sampling uncertainty. One pair per task cannot estimate repeatability. No population lift or cross-harness claim."
        ),
    }


def blind_packet(run):
    """Release neutral, scored evidence only; never export the key, prompt or raw trace."""
    manifest = load(run / "manifest.json")
    if manifest["protocol"] != 3:
        raise ValueError("blinded diagnostics require the supplied-instructions study")
    binding = digest((run / "manifest.json").read_bytes())
    rows = []
    for slot in manifest["slots"]:
        path = run / f"{slot['id']}.result.json"
        if not path.exists():
            continue
        outcome = load(path)
        rows.append(
            {
                "case_id": digest(f"{binding}:{slot['id']}".encode()),
                "workflow": slot["task"],
                "handoff_applicable": slot["handoff_applicable"],
                "science": {"pass": outcome["pass"], "reason": outcome["reason"]},
                "selection": outcome.get("science_run_selection"),
                "handoff": {k: outcome["handoff"][k] for k in ("pass", "reason")},
                "joint": outcome["joint"],
            }
        )
    return sorted(rows, key=lambda row: row["case_id"])
