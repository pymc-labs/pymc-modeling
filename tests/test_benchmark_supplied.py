"""Local protocol-3 design checks; no participant or service is involved."""

from collections import Counter
from pathlib import Path

import pytest
from test_benchmark_exposure import mini_repo

from benchmark import supplied

REPO = Path(__file__).resolve().parents[1]
OWNERS = {
    "pymc-modeling": Path("plugins/pymc-core/skills/pymc-modeling"),
    "pymc-mlflow": Path("plugins/pymc-mlops/skills/pymc-mlflow"),
}


def test_seeded_interleaving_and_case_mix():
    first_arms = {task: set() for task in OWNERS}
    abstentions = set()
    workflow_orders = set()
    tracking_orders = set()
    for seed in range(256):
        rows = list(supplied.schedule(seed))
        assert rows == list(supplied.schedule(seed))
        assert [task for task, _, _ in rows] == list(OWNERS) * 6
        assert len({fixture for _, fixture, _ in rows}) == 12
        orders = {}
        for task in OWNERS:
            pairs = [(fixture, arms) for t, fixture, arms in rows if t == task]
            assert all(sorted(arms) == ["control", "skills"] for _, arms in pairs)
            assert Counter(arms[0] for _, arms in pairs) == {"control": 3, "skills": 3}
            orders[task] = tuple(
                i for i, (_, arms) in enumerate(pairs) if arms[0] == "skills"
            )
            first_arms[task].add(orders[task])
            if task == "pymc-mlflow":
                abstain = tuple(
                    i for i, (fixture, _) in enumerate(pairs) if fixture % 4 == 3
                )
                assert len(abstain) == 2
                abstentions.add(abstain)
                tracking_orders.add((orders[task], abstain))
        workflow_orders.add(tuple(orders.values()))
    # All legal per-workflow choices occur. Neither the other workflow's order
    # nor the tracking stratum is fixed by the tracking workflow's arm order.
    assert all(len(orders) == 20 for orders in first_arms.values())
    assert len(abstentions) == 15
    assert len(workflow_orders) > 20 and len(tracking_orders) > 20


@pytest.mark.parametrize("task", OWNERS)
def test_only_the_owning_root_and_its_references_are_supplied(task):
    owner = REPO / OWNERS[task]
    control, empty = supplied.materials(REPO, task, "control")
    assert control == b"Follow TASK.md and return the requested files."
    assert empty == {}
    treated = supplied.materials(REPO, task, "skills")
    assert treated == supplied.materials(REPO, task, "skills")
    message, refs = treated
    root = (owner / "SKILL.md").read_bytes()
    assert message.startswith(control + b"\n\n") and message.endswith(root)
    guide = message[len(control) : -len(root)]
    assert b"references/" in guide and b"TASK.md" in guide
    assert all(
        skill_md.read_bytes() not in guide
        for skill_md in REPO.glob("plugins/*/skills/*/SKILL.md")
    )
    assert refs == {
        path.relative_to(owner).as_posix(): path.read_bytes()
        for path in (owner / "references").rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("name", ["SKILL.md", "references", "references/tracking.md"])
def test_treatment_rejects_source_symlinks(tmp_path, name):
    repo = mini_repo(tmp_path)
    original = repo / OWNERS["pymc-mlflow"] / name
    dest = original.rename(tmp_path / "outside")
    original.symlink_to(dest)
    with pytest.raises(ValueError, match="symlink"):
        supplied.materials(repo, "pymc-mlflow", "skills")
