"""Native, skills-only exposure of the 13 canonical skills in a participant workspace.

Packaging is not proof of discovery. `stage` only places real files where each
harness documents that it looks; whether a live harness actually lists the skills
must be observed by the operator (see benchmark/WORKERS.md). Nothing here starts
a model or executes skill content.
"""

import hashlib
import os
import re
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path

HARNESSES = ("omp", "claude", "agy")

# Project-level skill root, relative to the participant workspace, per harness.
SKILL_ROOTS = {
    "omp": Path(".omp/skills"),
    "claude": Path(".claude/skills"),
    "agy": Path(".agents/skills"),
}

SKILLS = (
    "arviz-diagnostics",
    "bambi-modeling",
    "causalpy-inference",
    "nutpie-sampling",
    "prior-elicitation",
    "pymc-extras",
    "pymc-marketing-causal",
    "pymc-marketing-choice",
    "pymc-marketing-clv",
    "pymc-marketing-mmm",
    "pymc-mlflow",
    "pymc-modeling",
    "pytensor-workflows",
)

# Participant runtimes are separate external resources. The checked stacks are
# mutually incompatible (core: PyMC 6.5 + PyTensor 3.4; extras: PyMC 6.4 +
# pymc-extras 0.17; marketing and MLflow: PyMC 6.4 + PyMC-Marketing 1.5;
# CausalPy: 0.9.x on PyMC 5.28), so a worker image serves exactly one profile
# and all arms of a task must use the same image.
RUNTIME_PROFILES = {
    "arviz-diagnostics": "core",
    "bambi-modeling": "core",
    "causalpy-inference": "causalpy",
    "nutpie-sampling": "core",
    "prior-elicitation": "core",
    "pymc-extras": "extras",
    "pymc-marketing-causal": "marketing",
    "pymc-marketing-choice": "marketing",
    "pymc-marketing-clv": "marketing",
    "pymc-marketing-mmm": "marketing",
    "pymc-mlflow": "marketing",
    "pymc-modeling": "core",
    "pytensor-workflows": "core",
}

# Harness configuration that must not pre-exist in the workspace or any ancestor
# (skills, rules, hooks, commands, agents, plugins, MCP and context files), so the
# arms differ only by the skill directories `stage` adds.
FOREIGN = frozenset(
    {
        ".omp", ".pi", ".claude", ".claude-plugin", ".agents", ".agent", "_agents",
        "_agent", ".gemini", ".codex", ".opencode", ".cursor", ".mcp.json",
        "AGENTS.md", "CLAUDE.md", "GEMINI.md",
    }
)  # fmt: skip

EPOCH = 946684800  # fixed mtime: archives of equal content are byte-identical
_FRONTMATTER_NAME = re.compile(r"^name:\s*(\S+)\s*$", re.MULTILINE)


def inventory(repository: Path) -> dict[str, Path]:
    """Map each canonical skill id to its single source directory."""
    found: dict[str, Path] = {}
    for skill_md in sorted(repository.resolve().glob("plugins/*/skills/*/SKILL.md")):
        if skill_md.resolve() != skill_md:
            raise ValueError(f"refusing symlink in canonical skill path: {skill_md}")
        directory = skill_md.parent
        if directory.name in found:
            raise ValueError(f"duplicate skill directory: {directory.name}")
        parts = skill_md.read_text(encoding="utf-8").split("---", 2)
        named = _FRONTMATTER_NAME.search(parts[1]) if len(parts) == 3 else None
        if parts[0].strip() or named is None or named.group(1) != directory.name:
            raise ValueError(f"{skill_md}: frontmatter name must equal directory name")
        found[directory.name] = directory
    if tuple(sorted(found)) != SKILLS:
        raise ValueError(f"skill inventory differs from the frozen 13: {sorted(found)}")
    return found


def _files(directory: Path) -> list[tuple[str, bytes, bool]]:
    """Regular files of a skill directory: (posix path, bytes, executable)."""
    out = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"refusing symlink in skill source: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"refusing non-regular skill source: {path}")
        rel = path.relative_to(directory)
        if "__pycache__" in rel.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        executable = bool(path.stat().st_mode & 0o111)
        out.append((rel.as_posix(), path.read_bytes(), executable))
    return out


def _digest(entries: Iterable[tuple[str, bytes, bool]]) -> str:
    h = hashlib.sha256()
    for rel, data, executable in sorted(entries, key=lambda e: e[0]):
        h.update(
            f"{rel}\0{int(executable)}\0{hashlib.sha256(data).hexdigest()}\n".encode()
        )
    return h.hexdigest()


def _entries(sources):
    for skill, source in sources.items():
        for rel, data, executable in _files(source):
            yield f"{skill}/{rel}", data, executable


def source_digest(repository: Path) -> str:
    """Hash the regular files that native staging would expose."""
    return _digest(_entries(inventory(repository)))


def exposure_digest(workspace: Path, harness: str) -> str:
    """Identity of what is packaged under the harness skill root (empty for control)."""
    workspace = Path(workspace)
    root = workspace / SKILL_ROOTS[_harness(harness)]
    for directory in (workspace, root.parent, root):
        if directory.is_symlink():
            raise ValueError(f"symlink in exposure: {directory}")
        if directory.exists() and not directory.is_dir():
            raise ValueError(f"not a directory in exposure: {directory}")
    entries = []
    for path in sorted(root.rglob("*")) if root.is_dir() else ():
        if path.is_symlink():
            raise ValueError(f"symlink in exposure: {path}")
        if path.is_file():
            executable = bool(path.stat().st_mode & 0o111)
            entries.append(
                (path.relative_to(root).as_posix(), path.read_bytes(), executable)
            )
        elif not path.is_dir():
            raise ValueError(f"not a regular file in exposure: {path}")
    return _digest(entries)


def discovered_skills(observed: Iterable[str]) -> list[str]:
    """Reduce a harness-reported skill list to the canonical ids it contains.

    Bundled or personal skills that are not among the 13 are ignored (record them
    separately). A canonical id that appears namespaced, aliased or twice means a
    second, differing copy was visible, which invalidates the slot.
    """
    names = list(observed)
    found = []
    for name in names:
        base = re.split(r"[/:]", name)[-1]
        if base in SKILLS:
            if name != base:
                raise ValueError(f"canonical skill visible under alias {name!r}")
            found.append(name)
    if len(set(found)) != len(found):
        raise ValueError("canonical skill listed more than once")
    return sorted(found)


def _harness(harness: str) -> str:
    if harness not in SKILL_ROOTS:
        raise ValueError(
            f"unsupported harness {harness!r}; expected one of {HARNESSES}"
        )
    return harness


def _check_clean(workspace: Path) -> None:
    for directory in (workspace, *workspace.parents):
        clash = sorted(name for name in FOREIGN if os.path.lexists(directory / name))
        if clash:
            raise ValueError(f"{directory} already holds harness components: {clash}")


def stage(
    workspace: Path,
    repository: Path,
    harness: str,
    treated: bool,
    *,
    expected_sha256=None,
) -> None:
    """Add the native skill directories for `harness`; add nothing for control.

    Both arms refuse a workspace (or ancestor) that already carries any harness
    configuration, so only the skill directories can differ. Skills are copied as
    real files: Antigravity ignores symlinked skills and symlinks do not survive
    transfer to a separate worker.
    """
    _harness(harness)
    workspace = Path(workspace)
    if workspace.is_symlink() or not workspace.is_dir():
        raise ValueError("workspace must be an existing real directory")
    workspace, repository = workspace.resolve(), Path(repository).resolve()
    if workspace.is_relative_to(repository) or repository.is_relative_to(workspace):
        raise ValueError("participant workspace must be outside the assessor checkout")
    _check_clean(workspace)
    sources = inventory(repository)
    if not treated:
        return

    top = SKILL_ROOTS[harness].parts[0]
    staging = Path(tempfile.mkdtemp(prefix=".exposure-", dir=workspace))
    try:
        root = staging / SKILL_ROOTS[harness]
        for rel, data, executable in _entries(sources):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o755 if executable else 0o644)
        for path in sorted(staging.rglob("*"), reverse=True):
            if path.is_dir():
                path.chmod(0o755)
            os.utime(path, (EPOCH, EPOCH))
        if (
            expected_sha256 is not None
            and exposure_digest(staging, harness) != expected_sha256
        ):
            raise ValueError("worker exposure differs from frozen revision")
        os.rename(staging / top, workspace / top)
    finally:
        shutil.rmtree(staging)
