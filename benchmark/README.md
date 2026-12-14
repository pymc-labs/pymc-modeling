# PyMC Ecosystem Outcome Benchmarks (`outcomes-v3.1`)

The benchmark suite in `benchmark/` measures whether skill revisions improve real Bayesian modeling outcomes rather than keyword recall. On each seeded problem, three fresh agents run under identical model, reasoning effort, tool policy, locked runtime profile, and wall-clock deadline:

- **`control`**: no PyMC Labs skills.
- **`previous`**: the prior committed skill release.
- **`candidate`**: the new committed skill release.

Each treatment arm exposes only the 13 canonical native skills (no plugin hooks, commands, or subagents). Submissions are scored strictly on scientific, predictive, causal, computational, and general best-practice outcomes, regardless of which skills the agent opens.

## Protocol 5 (`outcomes-v3.1`): Expert multi-regime modeling outcomes

Protocol 5 (`outcomes-v3.1`) evaluates **8 expert multi-regime modeling families** covering all 13 canonical skills. Prompts enforce **clean controls**: they state only the realistic scientific or engineering goal, neutral input schema, and required `output/` deliverables without pitfall warnings, API hints, or diagnostic checklists.

Each slot runs inside a kernel-enforced `bubblewrap` (`bwrap`) sandbox with read-only binds on `TASK.md`, `inputs/`, and staged skills (`.omp/skills/`), writable `output/`, and no network routes. Submitted artifacts are graded in an isolated `python -I` assessor subprocess (resource limits, network and subprocess guards) without executing participant code on the host.

### Five-pillar two-tier evaluation contract

Grading enforces five non-dogmatic Bayesian modeling pillars—genuine probabilistic inference in the target stack, natural-scale prior predictive discipline, computational faithfulness on decision-critical estimands, domain-appropriate model criticism and leakage-free validation, and reproducibility/modern stack hygiene—split into two reporting tiers plus quality-weighted speed:

- **Tier A (hard pass/fail):**
  - Scientific, predictive, causal, and decision accuracy against unforgiving seeded data-generating processes (beating naive baselines and matching calibrated oracle bounds).
  - Genuine MCMC verified directly from persisted `output/inference.nc` (`posterior` and `sample_stats` consistent with submitted predictions; `0` divergences, rank-normalized R-hat `<= 1.015`, bulk ESS `>= 400`, tail ESS `>= 300`, `MCSE / SD <= 0.06` on up to `25` decision-critical estimands).
  - Unprompted general Bayesian best practices (`best_practices`): modern ArviZ 1.x `DataTree` bracket indexing on PyMC 6+ runtimes, prior predictive check, posterior predictive audit, and explicit random seed.
- **Tier B (unprompted workflow-quality scorecard):** Non-gating telemetry (`workflow_by_arm` and `tier_b_score`) tracking `nutpie` and `pymc.dims` adoption, `log_likelihood` storage, ArviZ diagnostic calls, and predictive/sensitivity audit depth.
- **Co-primary continuous contrasts & `speed_quality`:** Paired differences on CRPS, calibration coverage, slope MAE, causal/counterfactual error, ROAS error, budget gain capture, and `speed_quality` (failed runs score `0.0`; passing runs are weighted by matched-triple relative speed).

### Task catalog (`python -m benchmark list-outcomes`)

| Task ID | Runtime | Regimes and targeted failure modes |
|---|---|---|
| `hsgp-scale-and-prior-sensitivity` | `core` | `gp_sparse_weakly_identified_ell`, `hsgp_boundary_extrapolation`, `sparse_p_near_n_shrinkage`: weakly identified GP lengthscale and structural prior sensitivity, large-N HSGP boundary extrapolation, and sparse `p ~ n` shrinkage vs non-sparse baselines |
| `extras-statespace-and-marginalization` | `extras` | `high_dim_discrete_occupancy_zip`, `hmm_regime_recovery`, `statespace_missing_blocks`: discrete latent marginalization (`pymc-extras`), 3-state HMM regime recovery, and structural state-space forecasting/imputation across missing observation blocks |
| `marketing-mmm-causal` | `marketing` | `geo_mmm_causal_dag_budget`, `geo_mmm_lift_risk_budget`: multidimensional (`geo x channel`) MMM with confounder/mediator/collider DAGs, baseline drift, lift-test calibration, and risk-adjusted budget optimization |
| `marketing-choice-clv` | `marketing` | `choice_launch_mvits`, `clv_rfm_holdout`: new-product launch cannibalization (`MVITS`) with pre-launch anomalies and net-incremental decisioning; chronological RFM CLV (`ParetoNBD` + `GammaGamma`) with spend-frequency audit |
| `bambi-distributional-loo` | `core` | `sparse_funnel_non_identity_link`, `heavy_tail_outliers_heteroscedastic`: hierarchical distributional/heteroscedastic non-identity-link regression (Gamma log-link and response-scale group marginal slopes) and heavy-tailed outlier LOO/stacking criticism |
| `pytensor-dims-and-custom-ops` | `core` | `broken_dims_broadcast_debug`, `custom_op_implicit_vjp`, `scan_nonlinear_dynamics`: multi-axis `pymc.dims` coordinate debugging and out-of-sample `pm.set_data`, non-elementary implicit response custom PyTensor `Op` with analytic VJP, and nonlinear `pytensor.scan` rollout |
| `causalpy-identification-audit` | `causalpy` | `sc_valid_identification`, `sc_anticipation_pretrend_trap`, `did_parallel_trends_violation`: valid Synthetic Control estimation, unidentifiable anticipation/pre-trend trap detection, and Difference-in-Differences parallel-trends violation detection |
| `mlops-restoration-audit` | `marketing` | `mmm_mlflow_restoration_base`, `mmm_mlflow_restoration_with_controls`: MLflow tracking and fresh-scope native `MMM.load` restoration on natural USD scale, `inference.nc` persistence beyond `autolog()`, and PII tracking governance |

### Locked worker runtimes

All four isolated Linux worker environments are locked in [worker-runtime/pixi.toml](../worker-runtime/pixi.toml) and [worker-runtime/pixi.lock](../worker-runtime/pixi.lock):

| Profile | Key locked stack |
|---|---|
| `core` | PyMC `6.5.x`, PyTensor `3.4.x`, ArviZ `1.3.x`, Bambi `0.22.x`, nutpie `0.16.x`, PreliZ `0.28.x`, Zarr `3.1+` |
| `extras` | PyMC `6.4.x`, PyTensor `3.3.8+`, `pymc-extras 0.17.x`, ArviZ `1.3.x`, nutpie `0.16.x`, PreliZ `0.28.x` |
| `marketing` | PyMC `6.4.x`, `pymc-marketing[zarr] 1.5.x`, `pymc-extras 0.16.x`, DoWhy, NetworkX, MLflow `3.18.x`, nutpie `0.16.x` |
| `causalpy` | CausalPy `0.9.x` (PyMC `5.28.5`), nutpie `0.16.x`, `h5netcdf` |

Install the locked worker environments with:

```bash
pixi install --locked --all --manifest-path worker-runtime/pixi.toml
```

## Offline verification and live campaigns

### Local offline checks (no live agents, network, or tokens)

```bash
# List executable Protocol 5 outcome families
pixi run --locked -e extras python -m benchmark list-outcomes

# Run all offline benchmark unit, exposure, core, marketing, and outcome tests
pixi run --locked -e extras python -m pytest -q tests/test_benchmark_*.py

# Run plugin packaging, hook, and skill-exposure tests
pixi run --locked -e extras python -m pytest -q tests/test_plugins.py tests/test_hooks.py tests/test_benchmark_exposure.py
```

### Running a qualified three-arm live campaign

Freeze both full commit hashes (`PREVIOUS_COMMIT` and `CANDIDATE_COMMIT`), choose a fresh private `--seed` never used for development or qualification, and run the isolated `bwrap` + `dispatch_gate` campaign runner (see [WORKERS.md](WORKERS.md) for qualification, sandboxing, and billing requirements):

```bash
pixi run --locked -e extras python -m benchmark.runner.campaign \
  /private/outcomes-v3-1-run \
  --runtime-dir worker-runtime \
  --previous PREVIOUS_COMMIT \
  --candidate CANDIDATE_COMMIT \
  --repeats 3 \
  --seed PRIVATE_SEED \
  --purpose held-out \
  --deadline 1500 \
  --parallel 6
```

Before executing any measured slot, the runner cold-qualifies `control`, `previous`, and `candidate` native skill discovery, verifies exact wire skill-card digests against the pinned commits, runs kernel read-only `bwrap` probes across all four runtimes, and writes a manifest-bound `handoff-qualification.json` receipt.

To inspect or re-aggregate a completed study directory:

```bash
pixi run --locked -e extras python -m benchmark report /private/outcomes-v3-1-run/study
```

## Interpreting reports and limits

- **Matched-triple contrasts:** `report.json` compares `candidate_minus_control`, `previous_minus_control`, and `candidate_minus_previous` on the exact same seeded instances, preserving both-pass ties, both-fail ties, discordant pairs, continuous contrasts, and unknown/infrastructure slots separately.
- **Within-suite generalization only:** Fresh held-out seeds prevent memorizing individual numbers, but all eight task families and their graders are public in this repository. Held-out results measure **within-suite generalization across fresh seeds**, not out-of-distribution generalization to unseen problem families.
- **No cross-protocol pooling:** Never compare unmatched runs across different models, harnesses, runtimes, or grader versions as a release effect. For example, pre-rename commits that instructed `idata.nc` instead of `inference.nc` are not directly comparable to `outcomes-v3.1` commits without a matched re-run.
- **No bundled live outputs:** Live campaign archives, transcripts, and `inference.nc` files stay outside Git.

## Historical protocols (1–4)

Historical Protocols 1–4 (`benchmark list`, 13 one-workflow-per-skill probes using `answer.json` and optional `handoff.json`) remain in the codebase as offline regression checks. Their prescribed-model tasks saturate across arms and must not be used to claim skill effectiveness.

### Original native discovery and revision comparison

```bash
pixi run --locked -e extras python -m benchmark plan /private/revision-study \
  /private/identity.json --compare PREVIOUS_COMMIT CANDIDATE_COMMIT --seed 321
pixi run --locked -e extras python -m benchmark export /private/revision-study s0001 /transfer/worker-1
pixi run --locked -e extras python -m benchmark start /private/revision-study s0001 /private/preflight-1.json
pixi run --locked -e extras python -m benchmark finish /private/revision-study s0001 submitted \
  --seconds 204 --reference evidence/run-1 --answer /private/intake/1/answer.json
pixi run --locked -e extras python -m benchmark report /private/revision-study
```

### Optional artifact handoff study

`python -m benchmark plan /private/handoff /private/identity.json --seed 0 --handoff` schedules six matched pairs (three grouped-prediction and three tracking cases) collecting `answer.json` (max 1 MiB) and `handoff.json` (max 16 MiB) independently. Live runs require an approved `handoff-qualification.json` bound to `manifest_sha256` with `purpose_ledger: true`, `zero_auxiliary_requests: true`, and operator authorization references (see [WORKERS.md](WORKERS.md#revision-preflight)).

### Supplied-instructions diagnostic

`python -m benchmark plan RUN IDENTITY --seed PRIVATE_SEED --supplied` evaluates receiving instructions without native skill discovery (empty skill catalogs in both arms; verbatim `benchmark first-message` dispatch and neutral `references/` tree verified by `references_sha256`). Use `python -m benchmark blind-packet RUN` to inspect redacted deliverables before unblinding arms.
