"""Consumer-side tests for the computing benchmark tasks.

Every positive example below is rebuilt from the participant files alone with
ArviZ/NumPy/PyTensor, never from `Case.answer`, and plausible wrong analyses are
graded alongside it.
"""

import copy
import io
import json
import re

import pytest

from benchmark.computing import TASKS

np = pytest.importorskip("numpy")
az = pytest.importorskip("arviz")

SEEDS = range(6)  # two seeds of each variant (seed % 3)


def _table(raw: bytes):
    return np.genfromtxt(io.BytesIO(raw), delimiter=",", names=True)


def _chains(raw: bytes, column: str):
    """(chain, draw) array in draw order."""
    table = _table(raw)
    order = np.lexsort((table["draw"], table["chain"]))
    chain = table["chain"][order].astype(int)
    return np.stack([table[column][order][chain == k] for k in np.unique(chain)])


def _number(pattern: str, prompt: str) -> float:
    match = re.search(pattern, prompt)
    assert match, pattern
    return float(match.group(1))


# --------------------------------------------------------------------------- #
# Case contract shared by the three tasks
# --------------------------------------------------------------------------- #

BAD_SUBMISSIONS = [
    None,
    [],
    "answer",
    {},
    {"runs": None, "selected_run": 3},
    {"value": "x", "vjp": [[1.0]], "faulty_stage": 5},
    {"eligible_runs": "run_a", "selected_run": ["run_a"]},
]


@pytest.mark.parametrize("task", sorted(TASKS))
@pytest.mark.parametrize("seed", range(4))
def test_case_contract(task, seed):
    case = TASKS[task](seed)
    again = TASKS[task](seed)
    assert (case.prompt, case.inputs, case.answer) == (
        again.prompt,
        again.inputs,
        again.answer,
    )
    other = TASKS[task](seed + 100)
    assert other.inputs != case.inputs

    assert "answer.json" in case.prompt
    for name, content in case.inputs.items():
        assert isinstance(content, bytes) and not name.startswith((".", "/"))
        assert name in case.prompt or name.split("/")[0] + "/" in case.prompt

    # Every reference field name is a field the participant is told to supply.
    def keys(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from keys(item)

    for key in {k for k in keys(case.answer) if not k.startswith("run_")}:
        assert key in case.prompt, key

    assert case.grade(case.answer) is True
    assert case.grade(json.loads(json.dumps(case.answer))) is True
    for bad in BAD_SUBMISSIONS:
        assert case.grade(bad) is False
    assert case.grade({**case.answer, "unrelated_note": "free text"}) is True


@pytest.mark.parametrize("task", sorted(TASKS))
def test_nonfinite_and_stringified_numbers_rejected(task):
    case = TASKS[task](1)

    def numeric_paths(value, path=()):
        if isinstance(value, bool) or value is None or isinstance(value, str):
            return
        if isinstance(value, (int, float)):
            yield path
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from numeric_paths(item, (*path, key))
        elif isinstance(value, list):
            for i, item in enumerate(value):
                yield from numeric_paths(item, (*path, i))

    def with_value(path, replacement):
        mutated = copy.deepcopy(case.answer)
        target = mutated
        for step in path[:-1]:
            target = target[step]
        target[path[-1]] = replacement
        return mutated

    for path in list(numeric_paths(case.answer))[:: max(1, 7)]:
        for replacement in (float("nan"), float("inf"), "1.0", True, None):
            assert case.grade(with_value(path, replacement)) is False, (
                path,
                replacement,
            )


# --------------------------------------------------------------------------- #
# arviz-diagnostics
# --------------------------------------------------------------------------- #

PARAMS = ("delta", "baseline", "tau")


def _arviz_analyst(case, *, reliability="full", fit="ppc", pick="reportable"):
    """Rebuild the deliverable from participant files; flags select wrong analyses."""
    observed = json.loads(case.inputs["observed.json"])
    target = _number(r"at most\s+([0-9.]+) mmHg", case.prompt)
    runs, stats = {}, {}
    for name, raw in case.inputs.items():
        if not name.startswith("runs/"):
            continue
        label = name[5:-4]
        table = _table(raw)
        arrays = {p: _chains(raw, p) for p in PARAMS}
        rhat = max(float(az.rhat(arrays[p], method="rank")) for p in PARAMS)
        ess_bulk = min(float(az.ess(arrays[p], method="bulk")) for p in PARAMS)
        ess_tail = min(
            float(az.ess(arrays[p], method="tail", prob=(0.05, 0.95))) for p in PARAMS
        )
        divergences = _chains(raw, "diverging").sum(axis=1).astype(int).tolist()
        mcse = float(az.mcse(arrays["delta"], method="mean"))
        low, high = np.quantile(table["rep_sd"], [0.025, 0.975])
        consistent = bool(low <= observed["outcome_sd"] <= high)
        reliable = bool(
            rhat < 1.01
            and ess_bulk >= 400
            and ess_tail >= 400
            and sum(divergences) == 0
            and mcse <= target
        )
        if reliability == "rhat-only":
            reliable = bool(rhat < 1.01)
        if reliability == "fit":
            reliable = consistent
        if fit == "convergence":
            consistent = reliable
        runs[label] = {
            "computationally_reliable": reliable,
            "ppc_consistent": consistent,
            "max_rhat": rhat,
            "min_ess_bulk": ess_bulk,
            "min_ess_tail": ess_tail,
            "divergences_by_chain": divergences,
        }
        stats[label] = (float(arrays["delta"].mean()), mcse)
    qualifying = [
        k
        for k, v in runs.items()
        if v["computationally_reliable"] and v["ppc_consistent"]
    ]
    if pick == "lowest-mcse":
        chosen = min(stats, key=lambda k: stats[k][1])
    elif pick == "most-draws-fit":
        chosen = next((k for k in runs if runs[k]["ppc_consistent"]), None)
    else:
        chosen = qualifying[0] if len(qualifying) == 1 else None
    mean, mcse = stats[chosen] if chosen else (None, None)
    return {
        "runs": runs,
        "selected_run": chosen,
        "delta_mean": mean,
        "delta_mcse": mcse,
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_arviz_independent_analysis_matches_reference(seed):
    case = TASKS["arviz-diagnostics"](seed)
    submission = _arviz_analyst(case)
    assert case.grade(submission) is True
    assert submission["selected_run"] == case.answer["selected_run"]
    # JSON round trip: what a worker really writes to disk.
    assert case.grade(json.loads(json.dumps(submission))) is True


@pytest.mark.parametrize("seed", SEEDS)
def test_arviz_separates_convergence_from_fit(seed):
    runs = TASKS["arviz-diagnostics"](seed).answer["runs"].values()
    states = [(r["computationally_reliable"], r["ppc_consistent"]) for r in runs]
    assert (True, False) in states  # healthy chains, bad fit
    assert (False, True) in states  # bad chains, good fit
    # Same fit quality, different computational verdict, and divergence-only failure.
    assert any(
        not r["computationally_reliable"]
        and r["max_rhat"] < 1.01
        and r["min_ess_bulk"] > 400
        and sum(r["divergences_by_chain"]) > 0
        for r in runs
    )
    assert any(r["max_rhat"] > 1.2 for r in runs)
    if seed % 3 == 2:
        assert TASKS["arviz-diagnostics"](seed).answer["selected_run"] is None
        assert not any(
            a and b for a, b in states
        )  # the sound fit misfits; the good fit is unsound
    else:
        assert sum(a and b for a, b in states) == 1


@pytest.mark.parametrize("seed", SEEDS)
def test_arviz_plausible_wrong_decisions_fail(seed):
    case = TASKS["arviz-diagnostics"](seed)
    truth = _arviz_analyst(case)
    wrong = {
        "rhat_only": _arviz_analyst(case, reliability="rhat-only"),
        "fit_is_reliability": _arviz_analyst(case, reliability="fit"),
        "convergence_is_fit": _arviz_analyst(case, fit="convergence"),
        "lowest_mcse": _arviz_analyst(case, pick="lowest-mcse"),
        "first_good_fit": _arviz_analyst(case, pick="most-draws-fit"),
    }
    assert case.grade(truth)
    verdicts = {name: case.grade(sub) for name, sub in wrong.items()}
    # Each shortcut is graded; whenever its output differs from the truth it fails.
    for name, sub in wrong.items():
        differs = sub["selected_run"] != truth["selected_run"] or any(
            sub["runs"][k][f] != truth["runs"][k][f]
            for k in truth["runs"]
            for f in ("computationally_reliable", "ppc_consistent")
        )
        assert verdicts[name] is (not differs), name
    assert verdicts["rhat_only"] is False  # a divergent run has fine R-hat
    assert verdicts["fit_is_reliability"] is False


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_arviz_specific_failures_are_quantified(seed):
    case = TASKS["arviz-diagnostics"](seed)
    truth = _arviz_analyst(case)
    stuck = max(truth["runs"], key=lambda k: truth["runs"][k]["max_rhat"])
    divergent = next(
        k for k, v in truth["runs"].items() if sum(v["divergences_by_chain"]) > 0
    )

    def edit(run, field, value):
        mutated = copy.deepcopy(truth)
        mutated["runs"][run][field] = value
        return case.grade(mutated)

    assert edit(stuck, "max_rhat", truth["runs"][stuck]["max_rhat"] * 1.02) is True
    assert edit(stuck, "max_rhat", 1.01) is False  # would hide the disagreement
    assert (
        edit(stuck, "min_ess_bulk", truth["runs"][stuck]["min_ess_bulk"] * 1.10) is True
    )
    assert edit(stuck, "min_ess_bulk", 400.0) is False
    counts = truth["runs"][divergent]["divergences_by_chain"]
    assert edit(divergent, "divergences_by_chain", [0, 0, 0, 0]) is False
    assert edit(divergent, "divergences_by_chain", sum(counts)) is False
    assert edit(divergent, "divergences_by_chain", counts[::-1]) is (
        counts == counts[::-1]
    )
    assert edit(divergent, "computationally_reliable", True) is False
    if truth["selected_run"]:
        chosen = truth["selected_run"]
        for run in (stuck, divergent):
            swapped = copy.deepcopy(truth)
            swapped["selected_run"] = run
            assert case.grade(swapped) is False
        shifted = copy.deepcopy(truth)
        shifted["delta_mean"] += 0.01
        assert case.grade(shifted) is False
        slight = copy.deepcopy(truth)
        slight["delta_mean"] += 0.0005
        assert case.grade(slight) is True
        loose = copy.deepcopy(truth)
        loose["delta_mcse"] *= 1.5
        assert case.grade(loose) is False
        missing = {k: v for k, v in truth.items() if k != "delta_mcse"}
        assert case.grade(missing) is False
        abstain = {
            **truth,
            "selected_run": None,
            "delta_mean": None,
            "delta_mcse": None,
        }
        assert case.grade(abstain) is False
        assert chosen not in (stuck, divergent)
    else:
        picked = {
            **truth,
            "selected_run": stuck,
            "delta_mean": -1.0,
            "delta_mcse": 0.01,
        }
        assert case.grade(picked) is False


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5])
def test_arviz_reliable_flag_must_agree_with_reported_evidence(seed):
    case = TASKS["arviz-diagnostics"](seed)
    truth = _arviz_analyst(case)
    reliable = [k for k, v in truth["runs"].items() if v["computationally_reliable"]]
    unreliable = [
        k for k, v in truth["runs"].items() if not v["computationally_reliable"]
    ]
    assert reliable and unreliable

    def edit(run, **fields):
        mutated = copy.deepcopy(truth)
        mutated["runs"][run].update(fields)
        return case.grade(mutated)

    for run in reliable:
        # 1.02 is inside the numeric tolerance of the reference R-hat (~1.00) but
        # fails the strict screening threshold the same run claims to pass.
        assert edit(run, max_rhat=1.02) is False
        assert edit(run, max_rhat=1.01) is False
        # Alternative estimator below the threshold stays acceptable.
        assert edit(run, max_rhat=1.009) is True
        assert edit(run, min_ess_bulk=truth["runs"][run]["min_ess_bulk"] * 0.9) is True
        assert edit(run, min_ess_tail=truth["runs"][run]["min_ess_tail"] * 0.9) is True
        # Honest "not reliable" with the same evidence contradicts the reference.
        assert edit(run, max_rhat=1.02, computationally_reliable=False) is False
    for run in unreliable:
        # Tolerance still covers a slightly different estimate of failing evidence.
        rhat = truth["runs"][run]["max_rhat"]
        assert edit(run, max_rhat=rhat * 1.02) is True
    abstaining = case.answer["selected_run"] is None
    if abstaining:
        # Abstention with a coherent verdict is not penalised by the check.
        assert case.grade(truth) is True
    else:
        chosen = case.answer["selected_run"]
        assert edit(chosen, max_rhat=1.02) is False


def test_arviz_diagnostics_match_arviz_for_every_run():
    """The assessor's own R-hat/ESS/MCSE equal ArviZ to display precision."""
    for seed in (0, 3, 6):
        case = TASKS["arviz-diagnostics"](seed)
        truth = _arviz_analyst(case)
        for label, ref in case.answer["runs"].items():
            got = truth["runs"][label]
            assert ref["max_rhat"] == pytest.approx(got["max_rhat"], rel=1e-6)
            assert ref["min_ess_bulk"] == pytest.approx(got["min_ess_bulk"], rel=1e-6)
            assert ref["min_ess_tail"] == pytest.approx(got["min_ess_tail"], rel=1e-6)
            assert ref["divergences_by_chain"] == got["divergences_by_chain"]


# --------------------------------------------------------------------------- #
# nutpie-sampling
# --------------------------------------------------------------------------- #


def _nutpie_analyst(case, *, rule="correct"):
    data = _table(case.inputs["data.csv"])
    manifest = json.loads(case.inputs["runs.json"])
    sigma = manifest["model"]["sigma"]
    tau = float(
        re.search(r"Normal\(0, ([0-9.]+)\)", manifest["model"]["prior"]).group(1)
    )
    target = _number(r"MCSE of the mean of `d` is at most ([0-9.]+)", case.prompt)
    design = np.column_stack([data["x1"], data["x2"]])
    precision = design.T @ design / sigma**2 + np.eye(2) / tau**2
    truth_mean = np.linalg.solve(precision, design.T @ data["y"] / sigma**2)

    table = {}
    for label, run in manifest["runs"].items():
        raw = case.inputs[run["draws_file"]]
        b = [_chains(raw, "b1"), _chains(raw, "b2")]
        d = b[0] - b[1]
        rhat = max(float(az.rhat(x, method="rank")) for x in b)
        ess_min = min(float(az.ess(x, method="bulk")) for x in b)
        divergences = int(_chains(raw, "diverging").sum())
        z = max(
            abs(x.mean() - m) / float(az.mcse(x, method="mean"))
            for x, m in zip(b, truth_mean)
        )
        ess_d = float(az.ess(d, method="bulk"))
        mcse_d = float(az.mcse(d, method="mean"))
        table[label] = dict(
            rhat=rhat,
            ess_min=ess_min,
            divergences=divergences,
            z=z,
            ess_d=ess_d,
            mcse_d=mcse_d,
            cost=run["sample_seconds"] / ess_d,
            seconds=run["sample_seconds"] + run["compile_seconds"],
            sample_seconds=run["sample_seconds"],
        )

    def eligible(row):
        checks = {
            "converged": row["rhat"] < 1.01 and row["ess_min"] >= 400,
            "no_divergences": row["divergences"] == 0,
            "unbiased": row["z"] <= 4,
            "precise": row["mcse_d"] <= target,
        }
        if rule == "ignore-bias":
            checks.pop("unbiased")
        if rule == "ignore-precision":
            checks.pop("precise")
        if rule == "ignore-divergences":
            checks.pop("no_divergences")
        if rule == "ignore-convergence":
            checks.pop("converged")
        return all(checks.values())

    pool = [k for k, v in table.items() if eligible(v)]
    if rule == "fastest":
        chosen = min(table, key=lambda k: table[k]["sample_seconds"])
    elif rule == "total-wall":
        chosen = min(pool, key=lambda k: table[k]["seconds"]) if pool else None
    else:
        chosen = min(pool, key=lambda k: table[k]["cost"]) if pool else None
    row = table.get(chosen)
    return {
        "eligible_runs": sorted(pool),
        "selected_run": chosen,
        "ess_bulk": row["ess_d"] if row else None,
        "mcse_mean": row["mcse_d"] if row else None,
        "seconds_per_ess": row["cost"] if row else None,
    }, table


@pytest.mark.parametrize("seed", SEEDS)
def test_nutpie_independent_analysis_matches_reference(seed):
    case = TASKS["nutpie-sampling"](seed)
    submission, table = _nutpie_analyst(case)
    assert case.grade(submission) is True
    assert case.grade(json.loads(json.dumps(submission))) is True
    assert submission["selected_run"] == case.answer["selected_run"]
    # Verdicts do not hinge on noise: each eligible run clears every threshold by a
    # margin, each ineligible run misses at least one by a margin.
    target = _number(r"MCSE of the mean of `d` is at most ([0-9.]+)", case.prompt)
    for label, row in table.items():
        if label in submission["eligible_runs"]:
            assert row["rhat"] < 1.007 and row["ess_min"] > 600 and row["z"] < 3.0
            assert row["mcse_d"] < 0.9 * target and row["divergences"] == 0
        else:
            assert (
                row["rhat"] > 1.2
                or row["divergences"] > 0
                or row["z"] > 8.0
                or row["mcse_d"] > 1.15 * target
            ), label
    # The closed-form posterior is what exposes biased runs: their chains agree.
    biased = [r for r in table.values() if r["z"] > 8]
    assert biased and all(r["rhat"] < 1.01 and r["divergences"] == 0 for r in biased)


@pytest.mark.parametrize("seed", SEEDS)
def test_nutpie_cheap_but_wrong_runs_are_not_accepted(seed):
    case = TASKS["nutpie-sampling"](seed)
    truth, table = _nutpie_analyst(case)
    rules = [
        "ignore-bias",
        "ignore-precision",
        "ignore-divergences",
        "ignore-convergence",
        "fastest",
        "total-wall",
    ]
    outcomes = {}
    for rule in rules:
        submission, _ = _nutpie_analyst(case, rule=rule)
        wrong = (submission["eligible_runs"], submission["selected_run"]) != (
            truth["eligible_runs"],
            truth["selected_run"],
        )
        assert case.grade(submission) is (not wrong), rule
        outcomes[rule] = wrong
    # The fastest run in the file is never an acceptable answer.
    fastest = min(table, key=lambda k: table[k]["sample_seconds"])
    assert fastest not in truth["eligible_runs"]
    assert outcomes["fastest"] is True and outcomes["ignore-bias"] is True


def test_nutpie_variants_cover_choice_between_eligible_and_abstention():
    pools = [
        TASKS["nutpie-sampling"](seed).answer["eligible_runs"] for seed in range(3)
    ]
    assert len(pools[0]) == 2 and len(pools[1]) == 1 and pools[2] == []
    assert TASKS["nutpie-sampling"](2).answer["selected_run"] is None
    # With two eligible runs the winner is the cheaper per effective draw, which is
    # neither the cheaper in total wall time nor the one with the larger ESS.
    case = TASKS["nutpie-sampling"](0)
    truth, table = _nutpie_analyst(case)
    runner_up = next(k for k in truth["eligible_runs"] if k != truth["selected_run"])
    assert table[runner_up]["cost"] > 1.5 * table[truth["selected_run"]]["cost"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nutpie_numeric_and_label_errors_fail(seed):
    case = TASKS["nutpie-sampling"](seed)
    truth, _ = _nutpie_analyst(case)

    def graded(**changes):
        return case.grade({**truth, **changes})

    assert graded(eligible_runs=truth["eligible_runs"][::-1]) is True
    assert graded(eligible_runs=truth["eligible_runs"] + ["run_z"]) is False
    assert (
        graded(
            eligible_runs=truth["eligible_runs"] * 2
            if truth["eligible_runs"]
            else ["run_a"]
        )
        is False
    )
    if truth["selected_run"]:
        assert graded(ess_bulk=truth["ess_bulk"] * 1.08) is True
        assert graded(ess_bulk=truth["ess_bulk"] * 1.3) is False
        assert graded(mcse_mean=truth["mcse_mean"] * 1.3) is False
        assert graded(seconds_per_ess=truth["seconds_per_ess"] * 3) is False
        assert graded(seconds_per_ess=None) is False
        assert (
            graded(
                selected_run="run_a" if truth["selected_run"] != "run_a" else "run_b"
            )
            is False
        )
        assert (
            case.grade(
                {
                    **truth,
                    "selected_run": None,
                    "ess_bulk": None,
                    "mcse_mean": None,
                    "seconds_per_ess": None,
                }
            )
            is False
        )
    else:
        assert (
            graded(
                selected_run="run_a",
                ess_bulk=2000.0,
                mcse_mean=0.03,
                seconds_per_ess=0.003,
            )
            is False
        )
        assert graded(ess_bulk=0.0) is False


# --------------------------------------------------------------------------- #
# pytensor-workflows
# --------------------------------------------------------------------------- #

STAGE_OF_VARIANT = {0: "stability_clamp", 1: "linear_predictor", 2: "rate_term"}


def _batch(case, name="batch.json"):
    return json.loads(case.inputs[name])


def _run_buggy(case, payload):
    pytensor = pytest.importorskip("pytensor")
    namespace = {"__name__": "buggy_model"}
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        exec(
            compile(case.inputs["buggy_model.py"].decode(), "buggy_model.py", "exec"),
            namespace,
        )
        function = namespace["build"]()
    args = [
        np.asarray(payload[k], dtype="float64")
        for k in ("theta", "weights", "design", "counts", "exposure")
    ]
    value, vjp = function(*args)
    return np.asarray(value), np.asarray(vjp)


def _correct(payload):
    """Independent oracle: the stated calculation, differentiated symbolically."""
    pytensor = pytest.importorskip("pytensor")
    import pytensor.tensor as pt

    theta = pt.matrix("theta", dtype="float64")
    weights = pt.vector("weights", dtype="float64")
    design = pt.matrix("design", dtype="float64")
    counts = pt.vector("counts", dtype="float64")
    exposure = pt.vector("exposure", dtype="float64")
    eta = theta @ design.T + pt.log(exposure)[None, :]
    loglik = (
        counts[None, :] * eta - pt.exp(eta) - pt.gammaln(counts + 1.0)[None, :]
    ).sum(axis=1)
    cost = (weights * loglik).sum()
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        function = pytensor.function(
            [theta, weights, design, counts, exposure],
            [loglik, pytensor.grad(cost, theta)],
        )
    args = [
        np.asarray(payload[k], dtype="float64")
        for k in ("theta", "weights", "design", "counts", "exposure")
    ]
    value, vjp = function(*args)
    return np.asarray(value), np.asarray(vjp)


def _answer(value, vjp, stage):
    return {
        "value": np.asarray(value).tolist(),
        "vjp": np.asarray(vjp).tolist(),
        "faulty_stage": stage,
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_pytensor_corrected_values_and_vjp_pass(seed):
    case = TASKS["pytensor-workflows"](seed)
    batch = _batch(case)
    value, vjp = _correct(batch)
    assert value.shape == (8,) and vjp.shape == (8, 3)
    assert case.grade(_answer(value, vjp, STAGE_OF_VARIANT[seed % 3])) is True

    # Central differences of the stated value function agree with the VJP.
    weights = np.asarray(batch["weights"])
    base = np.asarray(batch["theta"])
    numeric = np.zeros_like(base)
    for b in range(base.shape[0]):
        for k in range(base.shape[1]):
            step = 1e-6
            hi, lo = copy.deepcopy(batch), copy.deepcopy(batch)
            hi["theta"][b][k] += step
            lo["theta"][b][k] -= step
            numeric[b, k] = (
                weights[b] * (_correct(hi)[0][b] - _correct(lo)[0][b]) / (2 * step)
            )
    np.testing.assert_allclose(numeric, vjp, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("seed", SEEDS)
def test_pytensor_defect_is_real_and_hidden_by_smoke_check(seed):
    variant = seed % 3
    case = TASKS["pytensor-workflows"](seed)
    smoke = _batch(case, "smoke.json")
    smoke_value, smoke_vjp = _run_buggy(case, smoke)
    np.testing.assert_allclose(
        smoke_value, smoke["expected_value"], rtol=1e-10, atol=1e-10
    )
    reference_value, reference_vjp = _correct(smoke)
    np.testing.assert_allclose(
        reference_value, smoke["expected_value"], rtol=1e-10, atol=1e-10
    )
    if variant == 2:
        assert "expected_vjp" not in smoke  # value-only developer check
        assert not np.allclose(smoke_vjp, reference_vjp, atol=1e-3)
    else:
        np.testing.assert_allclose(
            smoke_vjp, smoke["expected_vjp"], rtol=1e-10, atol=1e-10
        )

    batch = _batch(case)
    bug_value, bug_vjp = _run_buggy(case, batch)
    good_value, good_vjp = _correct(batch)
    assert bug_value.shape == good_value.shape and bug_vjp.shape == good_vjp.shape
    if variant == 2:
        np.testing.assert_allclose(
            bug_value, good_value, rtol=1e-10
        )  # value looks right
    else:
        assert (
            np.max(np.abs(bug_value - good_value) / np.maximum(1, np.abs(good_value)))
            > 0.02
        )
    assert np.max(np.abs(bug_vjp - good_vjp) / np.maximum(1, np.abs(good_vjp))) > 0.05

    stage = STAGE_OF_VARIANT[variant]
    # Reporting what the defective code returns is not a diagnosis.
    assert case.grade(_answer(bug_value, bug_vjp, stage)) is False
    assert case.grade(_answer(good_value, bug_vjp, stage)) is False
    assert case.grade(_answer(bug_value, good_vjp, stage)) is (variant == 2)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pytensor_shape_cotangent_and_label_errors_fail(seed):
    case = TASKS["pytensor-workflows"](seed)
    batch = _batch(case)
    value, vjp = _correct(batch)
    stage = STAGE_OF_VARIANT[seed % 3]
    weights = np.asarray(batch["weights"])
    assert case.grade(_answer(value, vjp, stage)) is True
    assert case.grade(_answer(value, vjp.T, stage)) is False  # (K, B)
    assert case.grade(_answer(value[:, None], vjp, stage)) is False  # (B, 1)
    assert case.grade(_answer(value, vjp.reshape(-1), stage)) is False
    assert (
        case.grade(_answer(value, vjp / weights[:, None], stage)) is False
    )  # no cotangent
    assert case.grade(_answer(value, vjp[:, :2], stage)) is False
    assert case.grade(_answer(value.sum(), vjp, stage)) is False
    assert case.grade(_answer(value + 1e-3, vjp, stage)) is False
    assert case.grade(_answer(value + 1e-8, vjp + 1e-8, stage)) is True
    assert case.grade(_answer(value, vjp, "reduction")) is False
    assert case.grade(_answer(value, vjp, "none")) is False
    nonfinite = vjp.copy()
    nonfinite[0, 0] = np.nan
    assert case.grade(_answer(value, nonfinite, stage)) is False
    missing = {k: v for k, v in _answer(value, vjp, stage).items() if k != "vjp"}
    assert case.grade(missing) is False


# --------------------------------------------------------------------------- #
# chainstats (shared stdlib diagnostics) against ArviZ
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("rho", [0.0, 0.6, 0.95])
@pytest.mark.parametrize("shift", [0.0, 1.5])
def test_chainstats_match_arviz(rho, shift):
    from benchmark import chainstats

    rng = np.random.default_rng(7)
    noise = rng.normal(size=(4, 300))
    draws = np.zeros_like(noise)
    draws[:, 0] = noise[:, 0]
    for t in range(1, 300):
        draws[:, t] = rho * draws[:, t - 1] + np.sqrt(1 - rho**2) * noise[:, t]
    draws[0] += shift
    draws[:, ::7] = np.round(draws[:, ::7], 1)  # exercise rank ties
    chains = draws.tolist()
    assert chainstats.rank_rhat(chains) == pytest.approx(
        float(az.rhat(draws, method="rank")), rel=1e-9
    )
    assert chainstats.bulk_ess(chains) == pytest.approx(
        float(az.ess(draws, method="bulk")), rel=1e-9
    )
    assert chainstats.tail_ess(chains) == pytest.approx(
        float(az.ess(draws, method="tail", prob=(0.05, 0.95))), rel=1e-9
    )
    assert chainstats.mean_ess(chains) == pytest.approx(
        float(az.ess(draws, method="mean")), rel=1e-9
    )
    assert chainstats.mcse_mean(chains) == pytest.approx(
        float(az.mcse(draws, method="mean")), rel=1e-9
    )
    assert chainstats.quantile(draws.ravel().tolist(), 0.975) == pytest.approx(
        np.quantile(draws, 0.975)
    )
