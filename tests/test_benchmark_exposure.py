"""Native skill packaging and control isolation for participant workspaces.

These tests inspect the files a worker would receive. They show that the right
bytes sit where each harness documents discovery; they cannot show that a live
harness lists the skills (that needs operator evidence, see benchmark/WORKERS.md).
"""

import io
import os
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark import exposure  # noqa: E402

HARNESS_ROOTS = {
    "omp": ".omp/skills",
    "claude": ".claude/skills",
    "agy": ".agents/skills",
}
PLUGINS = {"pymc-core", "pymc-marketing", "causalpy", "pymc-mlops"}
WRONG_COMPONENTS = {
    "hooks", "hooks.json", "commands", "agents", "rules", "plugin.json",
    ".claude-plugin", "marketplace.json", "AGENTS.md", "CLAUDE.md", "GEMINI.md",
}  # fmt: skip


def source_skills(repo=REPO):
    """Independent view of the repository: skill dir name -> {relative file: bytes}."""
    out = {}
    for skill_md in repo.glob("plugins/*/skills/*/SKILL.md"):
        files = {}
        for dirpath, dirnames, filenames in os.walk(skill_md.parent):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for name in filenames:
                if name.endswith((".pyc", ".pyo")):
                    continue
                path = Path(dirpath, name)
                files[path.relative_to(skill_md.parent).as_posix()] = path.read_bytes()
        out[skill_md.parent.name] = files
    return out


def snapshot(root):
    """Every path under root with kind, mode and content, symlinks not followed."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath, name)
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                out[rel] = ("link", os.readlink(path))
            elif path.is_dir():
                out[rel] = ("dir", path.stat().st_mode & 0o777)
            else:
                out[rel] = ("file", path.stat().st_mode & 0o777, path.read_bytes())
    return out


def participant(tmp_path, name="ws"):
    """A workspace as the controller leaves it: empty, then fixtures after staging."""
    ws = tmp_path / name
    ws.mkdir()
    return ws


def mini_repo(tmp_path):
    """Copy of just the real skill directories, free to be corrupted."""
    repo = tmp_path / "repo"
    for src in REPO.glob("plugins/*/skills"):
        shutil.copytree(
            src,
            repo / src.relative_to(REPO),
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    return repo


def test_actual_inventory_is_the_frozen_thirteen():
    found = exposure.inventory(REPO)
    on_disk = source_skills()
    assert sorted(found) == sorted(on_disk) == sorted(exposure.SKILLS)
    assert len(found) == 13
    assert {p.parents[1].name for p in found.values()} == PLUGINS
    assert set(exposure.RUNTIME_PROFILES) == set(exposure.SKILLS)
    # Marketing, extras, causalpy, and core pins conflict; no skill may need more than one.
    assert {exposure.RUNTIME_PROFILES[s] for s in exposure.SKILLS} == {
        "core",
        "extras",
        "marketing",
        "causalpy",
    }
    assert set(exposure.SKILL_ROOTS) == set(exposure.HARNESSES) == set(HARNESS_ROOTS)
    for harness, root in HARNESS_ROOTS.items():
        assert exposure.SKILL_ROOTS[harness] == Path(root)


@pytest.mark.parametrize("harness", sorted(HARNESS_ROOTS))
def test_treatment_packages_every_file_of_all_thirteen_skills(tmp_path, harness):
    ws = participant(tmp_path)
    exposure.stage(ws, REPO, harness, True)
    root = ws / HARNESS_ROOTS[harness]

    expected = source_skills()
    staged = {}
    for skill_dir in root.iterdir():
        assert skill_dir.is_dir() and not skill_dir.is_symlink()
        staged[skill_dir.name] = {
            p.relative_to(skill_dir).as_posix(): p.read_bytes()
            for p in skill_dir.rglob("*")
            if p.is_file()
        }
    assert staged == expected  # exact: same names, same files, same bytes, no extras

    # References and scripts are part of the delivered skill, not just SKILL.md.
    assert any(f.startswith("references/") for f in staged["pymc-modeling"])
    assert {
        "scripts/binomial_logp_op.py",
        "scripts/binomial_logp_jax.py",
    } <= staged["pytensor-workflows"].keys()
    assert all("LICENSE" in files and "SKILL.md" in files for files in staged.values())

    # Only the one native root exists; nothing else was added to the workspace.
    assert sorted(p.name for p in ws.iterdir()) == [
        HARNESS_ROOTS[harness].split("/")[0]
    ]
    for other, other_root in HARNESS_ROOTS.items():
        if other != harness:
            assert not (ws / other_root.split("/")[0]).exists()
    names = {p.name for p in ws.rglob("*")}
    assert not names & WRONG_COMPONENTS
    assert not [p for p in ws.rglob("*") if p.is_symlink()]
    assert not list(ws.glob(".exposure-*"))


@pytest.mark.parametrize("harness", sorted(HARNESS_ROOTS))
def test_control_receives_no_skill_material_and_otherwise_matches_treatment(
    tmp_path, harness
):
    arms = {}
    for treated in (False, True):
        ws = participant(tmp_path, f"ws{int(treated)}")
        (ws / "TASK.md").write_bytes(b"Solve it.\n")
        (ws / "data").mkdir()
        (ws / "data" / "obs.csv").write_bytes(b"x\n1\n")
        before = snapshot(ws)
        exposure.stage(ws, REPO, harness, treated)
        arms[treated] = (before, snapshot(ws), ws)

    before_c, after_c, ws_c = arms[False]
    before_t, after_t, ws_t = arms[True]
    assert after_c == before_c  # control: byte-for-byte untouched
    assert exposure.exposure_digest(ws_c, harness) == exposure.exposure_digest(
        participant(tmp_path, "empty"), harness
    )
    added = {k for k in after_t if k not in before_t}
    top = HARNESS_ROOTS[harness].split("/")[0]
    assert added and all(k == top or k.startswith(top + "/") for k in added)
    # Participant files were not touched in either arm.
    for rel in ("TASK.md", "data", "data/obs.csv"):
        assert after_t[rel] == before_t[rel]
    assert exposure.exposure_digest(ws_t, harness) != exposure.exposure_digest(
        ws_c, harness
    )


def test_exposure_is_portable_and_identical_across_harnesses_and_locations(tmp_path):
    digests = {}
    trees = {}
    for harness in sorted(HARNESS_ROOTS):
        for i in range(2):
            ws = participant(tmp_path, f"{harness}{i}")
            exposure.stage(ws, REPO, harness, True)
            digests[harness, i] = exposure.exposure_digest(ws, harness)
            root = ws / HARNESS_ROOTS[harness]
            trees[harness, i] = {
                k: v for k, v in snapshot(root).items() if v[0] != "dir"
            }
            # mtimes are normalised so archives of equal content are identical
            assert {p.stat().st_mtime for p in root.rglob("*")} == {
                float(exposure.EPOCH)
            }
    assert len(set(digests.values())) == 1  # same skills regardless of harness path
    assert all(trees[h, 0] == trees[h, 1] for h in HARNESS_ROOTS)

    # Round trip through a tar archive, as when moving the workspace to a worker.
    src = tmp_path / "omp0"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(src, arcname=".")
    buf.seek(0)
    dest = tmp_path / "worker"
    dest.mkdir()
    with tarfile.open(fileobj=buf) as tar:
        tar.extractall(dest, filter="data")
    assert snapshot(dest) == snapshot(src)
    assert exposure.exposure_digest(dest, "omp") == digests["omp", 0]


def test_digest_detects_incomplete_or_altered_packaging(tmp_path):
    ws = participant(tmp_path)
    exposure.stage(ws, REPO, "claude", True)
    good = exposure.exposure_digest(ws, "claude")
    root = ws / ".claude/skills"

    ref = root / "pymc-modeling/references/workflow.md"
    original = ref.read_bytes()
    ref.write_bytes(original + b"\nextra")
    assert exposure.exposure_digest(ws, "claude") != good
    ref.write_bytes(original)
    assert exposure.exposure_digest(ws, "claude") == good

    shutil.rmtree(root / "pytensor-workflows/scripts")  # SKILL.md-only copy
    assert exposure.exposure_digest(ws, "claude") != good

    link = root / "pymc-extras" / "leak"
    link.symlink_to("/etc/hostname")
    with pytest.raises(ValueError, match="symlink"):
        exposure.exposure_digest(ws, "claude")


def test_source_symlinks_and_caches_never_reach_the_worker(tmp_path):
    repo = mini_repo(tmp_path)
    skill = repo / "plugins/pymc-core/skills/pymc-modeling"
    secret = tmp_path / "host-secret.txt"
    secret.write_text("token")

    cache = skill / "references" / "__pycache__"
    cache.mkdir()
    (cache / "x.cpython-314.pyc").write_bytes(b"\0")
    (skill / "stale.pyc").write_bytes(b"\0")
    ws = participant(tmp_path)
    exposure.stage(ws, repo, "omp", True)
    staged = {p.name for p in (ws / ".omp").rglob("*")}
    assert "__pycache__" not in staged and "stale.pyc" not in staged
    assert b"token" not in b"".join(
        p.read_bytes() for p in (ws / ".omp").rglob("*") if p.is_file()
    )

    (skill / "references" / "leak.md").symlink_to(secret)
    ws2 = participant(tmp_path, "ws2")
    before = snapshot(ws2)
    with pytest.raises(ValueError, match="symlink"):
        exposure.stage(ws2, repo, "omp", True)
    assert snapshot(ws2) == before  # no partial exposure left behind


def test_modes_preserve_only_the_executable_bit(tmp_path):
    repo = mini_repo(tmp_path)
    script = (
        repo / "plugins/pymc-core/skills/pytensor-workflows/scripts/binomial_logp_op.py"
    )
    script.chmod(0o755)
    other = (
        repo
        / "plugins/pymc-core/skills/pytensor-workflows/scripts/binomial_logp_jax.py"
    )
    other.chmod(0o600)
    ws = participant(tmp_path)
    exposure.stage(ws, repo, "agy", True)
    scripts = ws / ".agents/skills/pytensor-workflows/scripts"
    assert (scripts / script.name).stat().st_mode & 0o777 == 0o755
    assert (scripts / other.name).stat().st_mode & 0o777 == 0o644
    assert (ws / ".agents/skills/pytensor-workflows").stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("treated", [False, True])
@pytest.mark.parametrize(
    "planted", [".claude", ".omp", ".agents", "AGENTS.md", "CLAUDE.md"]
)
def test_both_arms_refuse_a_workspace_with_foreign_configuration(
    tmp_path, planted, treated
):
    ws = participant(tmp_path)
    target = ws / planted
    if planted.endswith(".md"):
        target.write_text("always use skill X")
    else:
        (target / "skills").mkdir(parents=True)
    before = snapshot(ws)
    with pytest.raises(ValueError, match="already holds"):
        exposure.stage(ws, REPO, "omp", treated)
    assert snapshot(ws) == before


@pytest.mark.parametrize("planted", [".claude/skills", ".agents/skills", ".omp/skills"])
def test_an_ancestor_with_skills_would_leak_into_the_control(tmp_path, planted):
    outer = tmp_path / "outer"
    (outer / planted).mkdir(parents=True)
    ws = outer / "ws"
    ws.mkdir()
    with pytest.raises(ValueError, match="already holds"):
        exposure.stage(ws, REPO, "claude", False)
    assert list(ws.iterdir()) == []


def test_workspace_must_be_a_separate_real_directory(tmp_path):
    repo = mini_repo(tmp_path)
    inside = repo / "worker"
    inside.mkdir()
    with pytest.raises(ValueError, match="outside the assessor checkout"):
        exposure.stage(inside, repo, "omp", True)
    with pytest.raises(ValueError, match="outside the assessor checkout"):
        exposure.stage(tmp_path, repo, "omp", False)  # checkout nested in workspace
    with pytest.raises(ValueError, match="real directory"):
        exposure.stage(tmp_path / "missing", repo, "omp", True)
    real = participant(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="real directory"):
        exposure.stage(link, repo, "omp", True)
    with pytest.raises(ValueError, match="unsupported harness"):
        exposure.stage(real, repo, "gemini", True)
    assert list(real.iterdir()) == [] and list(inside.iterdir()) == []


def test_stage_is_not_repeatable_and_never_overwrites(tmp_path):
    ws = participant(tmp_path)
    exposure.stage(ws, REPO, "omp", True)
    before = snapshot(ws)
    with pytest.raises(ValueError, match="already holds"):
        exposure.stage(ws, REPO, "omp", True)
    assert snapshot(ws) == before


@pytest.mark.parametrize("damage", ["missing", "extra", "renamed", "unnamed"])
def test_a_changed_inventory_cannot_be_staged_as_the_thirteen(tmp_path, damage):
    repo = mini_repo(tmp_path)
    skills = repo / "plugins/pymc-core/skills"
    match damage:
        case "missing":
            shutil.rmtree(skills / "bambi-modeling")
        case "extra":
            shutil.copytree(skills / "pymc-extras", skills / "pymc-extras-two")
            (skills / "pymc-extras-two/SKILL.md").write_text(
                "---\nname: pymc-extras-two\ndescription: d\n---\n"
            )
        case "renamed":
            path = skills / "bambi-modeling/SKILL.md"
            path.write_text(
                path.read_text().replace("name: bambi-modeling", "name: bambi")
            )
        case "unnamed":
            (skills / "bambi-modeling/SKILL.md").write_text("no frontmatter\n")
    ws = participant(tmp_path)
    for treated in (False, True):  # control must not pass silently against a wrong repo
        with pytest.raises(ValueError):
            exposure.stage(ws, repo, "omp", treated)
    assert list(ws.iterdir()) == []


def test_discovered_skills_accepts_exactly_the_effective_canonical_inventory():
    bundled = ["update-config", "claude-api", "agy-customizations"]
    every = list(exposure.SKILLS)
    assert exposure.discovered_skills(reversed(every + bundled)) == sorted(every)
    assert exposure.discovered_skills(bundled) == []  # control with only built-ins
    assert exposure.discovered_skills(every[:-1]) == sorted(every[:-1])  # partial


@pytest.mark.parametrize(
    "observed",
    [
        ["pymc-modeling", "pymc-modeling"],
        ["pymc-modeling", "ns/pymc-modeling"],  # omp collision alias
        ["pymc-core:pymc-modeling"],  # plugin-namespaced copy (agy, claude plugin)
        ["acme:prior-elicitation"],
    ],
)
def test_discovered_skills_rejects_second_or_aliased_copies(observed):
    with pytest.raises(ValueError):
        exposure.discovered_skills(observed)


def test_catalog_keys_agree_with_the_exposed_skills():
    catalog = pytest.importorskip("benchmark.catalog", exc_type=ImportError)
    assert sorted(catalog.TASKS) == sorted(exposure.SKILLS)
