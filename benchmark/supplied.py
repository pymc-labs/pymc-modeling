"""Fixed-case assignment and direct skill exposure for protocol 3."""

import random
import stat
from collections.abc import Iterator
from pathlib import Path

from .exposure import inventory

_TASKS = ("pymc-modeling", "pymc-mlflow")
_REQUEST = b"Follow TASK.md and return the requested files."
_GUIDE = (
    b"\n\nThe following skill text is supplied directly. Resolve its references/... "
    b"links relative to the directory containing TASK.md. Only consult linked "
    b"material inside that references/ tree; do not follow links to sibling "
    b"skills, plugin commands or external resources.\n\n"
)


def schedule(seed: int) -> Iterator[tuple[str, int, tuple[str, str]]]:
    """Interleave six matched pairs per workflow, independently balancing arm order."""

    def stream(label):
        return random.Random(f"supplied-v3/{seed}/{label}")

    positions = range(6)
    skills_first = {
        task: stream(f"{task}/first-arm").sample(positions, 3) for task in _TASKS
    }
    abstain = stream("pymc-mlflow/abstention").sample(positions, 2)
    fixtures = stream("fixtures")
    # Distinct upper bits guarantee unique 63-bit seeds even across workflows.
    prefixes = iter(fixtures.sample(range(1 << 61), len(positions) * len(_TASKS)))
    for i in positions:
        for task in _TASKS:
            if task == "pymc-mlflow":
                suffix = 3 if i in abstain else fixtures.randrange(3)
            else:
                suffix = fixtures.randrange(4)
            fixture_seed = (next(prefixes) << 2) | suffix
            first = i in skills_first[task]
            arms = ("skills", "control") if first else ("control", "skills")
            yield task, fixture_seed, arms


def materials(repo: Path, task: str, arm: str) -> tuple[bytes, dict[str, bytes]]:
    """Return the exact first message and workspace-relative reference payloads."""
    if task not in _TASKS or arm not in ("control", "skills"):
        raise ValueError(f"unknown supplied-content task/arm: {task}/{arm}")
    if arm == "control":
        return _REQUEST, {}

    if any(path.is_symlink() for path in (repo, *repo.parents)):
        raise ValueError(f"refusing symlink in repository path: {repo}")
    owner = inventory(repo)[task]
    references = owner / "references"
    files = {}
    pending = [references]
    while pending:
        path = pending.pop()
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise ValueError(f"refusing symlink in supplied references: {path}")
        if stat.S_ISDIR(mode):
            pending.extend(sorted(path.iterdir(), reverse=True))
        elif stat.S_ISREG(mode) and path != references:
            files[path.relative_to(owner).as_posix()] = path.read_bytes()
        else:
            raise ValueError(f"invalid supplied reference path: {path}")
    return _REQUEST + _GUIDE + (owner / "SKILL.md").read_bytes(), files
