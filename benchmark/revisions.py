"""Three-arm revision studies: scheduling, immutable skill bytes and contrasts."""

import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
from itertools import permutations
from pathlib import Path

from . import exposure, handoff
from .assessor_runtime import packages

PROTOCOL = 4
ARMS = ("control", "previous", "candidate")
ORDERS = tuple(permutations(ARMS))
REQUEST = "Follow TASK.md and return the requested files."
EMPTY_EXPOSURE = hashlib.sha256(b"").hexdigest()
EMPTY_CARDS = hashlib.sha256(b"[]").hexdigest()
CONTRASTS = (
    ("previous", "control"),
    ("candidate", "control"),
    ("candidate", "previous"),
)


def schedule(seed, tasks, repeats):
    def stream(label):
        return random.Random(f"revision-v1/{seed}/{label}")

    rng = stream("fixtures")
    prefixes = iter(rng.sample(range(1 << 61), len(tasks) * repeats))
    order_rng = {task: stream(f"{task}/order") for task in tasks}
    abstentions = set(
        stream("tracking/eligibility").sample(range(repeats), max(1, repeats // 3))
        if repeats > 1 and "pymc-mlflow" in tasks
        else ()
    )
    orders = {}
    for i in range(repeats):
        for task in tasks:
            if i % len(ORDERS) == 0:
                orders[task] = order_rng[task].sample(ORDERS, len(ORDERS))
            if task == "pymc-mlflow":
                suffix = 3 if i in abstentions else rng.randrange(3)
            else:
                suffix = rng.randrange(4)
            yield task, (next(prefixes) << 2) | suffix, orders[task][i % len(ORDERS)]


def assessor_environment():
    probe = Path(__file__).with_name("assessor_runtime.py").resolve()
    with tempfile.TemporaryDirectory(prefix="assessor-environment-") as temp:
        isolated = subprocess.run(
            [sys.executable, "-I", str(probe)],
            cwd=temp,
            env=handoff.consumer_environment(temp),
            capture_output=True,
            timeout=10,
        )
    if isolated.returncode:
        raise ValueError(
            f"cannot identify isolated assessor packages: {isolated.stderr.decode().strip()}"
        )
    return {
        "platform": [
            platform.system(),
            platform.machine(),
            platform.python_implementation(),
        ],
        "controller_packages": packages(),
        "isolated_consumer_packages": json.loads(isolated.stdout),
    }


def is_commit_id(ref):
    return re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", ref) is not None


def _git(repo, *args, **kwargs):
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        env={
            **os.environ,
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_ALLOW_PROTOCOL": "",
        },
        stderr=subprocess.PIPE,
        check=False,
        **kwargs,
    )
    if result.returncode:
        raise ValueError(
            f"cannot read skill revision: {result.stderr.decode().strip()}"
        )
    return result.stdout


def snapshot(repo, ref, dest):
    """Materialize committed skill blobs only, without checkout hooks or filters."""
    commit = (
        _git(
            repo,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{ref}^{{commit}}",
            stdout=subprocess.PIPE,
        )
        .decode()
        .strip()
    )
    tree = _git(
        repo,
        "ls-tree",
        "-rz",
        "--full-tree",
        commit,
        "--",
        "plugins/",
        stdout=subprocess.PIPE,
    )
    files = []
    for row in tree.split(b"\0")[:-1]:
        meta, name = row.split(b"\t", 1)
        path = Path(name.decode())
        if len(path.parts) < 5 or path.parts[2] != "skills":
            continue
        mode, kind, oid = meta.split()
        if (
            kind != b"blob"
            or mode not in (b"100644", b"100755")
            or ".." in path.parts
            or path.is_absolute()
        ):
            raise ValueError(f"not a regular committed skill file: {path}")
        files.append((path, mode == b"100755", oid))
    with tempfile.TemporaryFile() as blobs:
        _git(
            repo,
            "cat-file",
            "--batch",
            input=b"".join(oid + b"\n" for _, _, oid in files),
            stdout=blobs,
        )
        blobs.seek(0)
        for path, executable, oid in files:
            header = blobs.readline().split()
            if len(header) != 3 or header[:2] != [oid, b"blob"]:
                raise ValueError(f"unavailable committed blob: {path}")
            size = int(header[2])
            data = blobs.read(size)
            if len(data) != size or blobs.read(1) != b"\n":
                raise ValueError(f"incomplete committed blob: {path}")
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o755 if executable else 0o644)
    return {"commit": commit, "exposure_sha256": exposure.source_digest(dest)}


def expected_exposure(manifest, arm):
    return (
        EMPTY_EXPOSURE
        if arm == "control"
        else manifest["skill_revisions"][arm]["exposure_sha256"]
    )


def verify_preflight(manifest, slot, evidence, decision):
    arm = slot["arm"]
    expected = expected_exposure(manifest, arm)
    cards = decision.get("expected_cards_sha256")
    policy = decision.get("card_policy_reference")
    if (
        not isinstance(policy, str)
        or not policy.strip()
        or not isinstance(cards, dict)
        or set(cards) != set(ARMS)
        or not all(
            isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
            for v in cards.values()
        )
        or cards["control"] != EMPTY_CARDS
        or any(cards[a] == EMPTY_CARDS for a in ARMS[1:])
        or evidence.get("cards_sha256") != cards[arm]
        or evidence.get("exposure_sha256") != expected
        or evidence.get("resolved_exposure_sha256") != expected
        or evidence.get("resolved_staged_origins") is not True
        or evidence.get("fixture_sha256") != slot["fixture_sha256"]
        or evidence.get("first_message_sha256")
        != hashlib.sha256(manifest["request"].encode()).hexdigest()
    ):
        raise ValueError(
            "no start: effective cards, staged reader, fixture, transfer or request mismatch"
        )


def _contrasts(pairs, paired, endpoint=None):
    if endpoint is not None:
        pairs = {
            key: {arm: outcome[endpoint] for arm, outcome in arms.items()}
            for key, arms in pairs.items()
        }
    return {
        f"{positive}_minus_{negative}": paired(pairs, positive, negative)
        for positive, negative in CONTRASTS
    }


def summarize(pairs, paired, task):
    first = next(iter(pairs.values()))["control"]
    row = {"primary": "science", "science": _contrasts(pairs, paired)}
    if "handoff" not in first:
        return row
    eligible = {
        key: pair
        for key, pair in pairs.items()
        if pair["control"]["handoff"]["reason"] != "not_applicable"
    }
    row.update(
        primary="joint",
        handoff=_contrasts(eligible, paired, "handoff"),
        handoff_not_applicable_cases=len(pairs) - len(eligible),
        joint=_contrasts(pairs, paired, "joint"),
    )
    if task == "pymc-mlflow":
        from collections import Counter

        abstention = {key: pair for key, pair in pairs.items() if key not in eligible}
        row["by_eligibility"] = {
            label: {
                "science": _contrasts(cases, paired),
                "joint": _contrasts(cases, paired, "joint"),
            }
            for label, cases in (("eligible", eligible), ("abstention", abstention))
        }
        row["by_eligibility"]["abstention"]["handoff_absence"] = _contrasts(
            abstention, paired, "handoff_absence"
        )
        row["science_run_selection_by_arm"] = {
            arm: dict(
                Counter(
                    pair[arm].get("science_run_selection", "unobserved")
                    for pair in pairs.values()
                )
            )
            for arm in ARMS
        }
    return row
