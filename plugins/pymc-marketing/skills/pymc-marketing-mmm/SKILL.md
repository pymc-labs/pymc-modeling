---
name: pymc-marketing-mmm
description: >-
  Build, calibrate, diagnose, and optimize Marketing Mix Models (MMM) with
  PyMC-Marketing. Use for standard and multidimensional MMM (geo/channel/funnel),
  adstock and saturation transformations, Fourier seasonality, time-varying
  parameters, lift-test calibration, ROAS/mROAS attribution, BudgetOptimizer
  risk-adjusted budget allocation, and native MMM persistence.
---

# PyMC-Marketing: Marketing Mix Modeling (MMM)

Build identifiable, decision-relevant Marketing Mix Models and translate
posterior uncertainty into constrained budget allocations.

## Resolve compatibility first

This guidance targets PyMC-Marketing `1.3–1.5` (PyMC `>=6.4.0,<6.5.0`, ArviZ
`1.2+` DataTree, `pymc-extras >=0.16,<0.17`; `1.2.x` pinned PyMC `>=6.3.1,<6.4.0` and `pymc-extras >=0.15,<0.16`). Do not mutate or downgrade a
working environment without user confirmation. Inspect installed versions and
signatures (`inspect.signature(MMM)`, `help(BudgetOptimizer)`) before adapting
examples to another release.

## Workflow

1. **Audit data and cadence.** Establish target KPI, cadence (weekly or daily),
   geo/segment dimensions, media spend/impression columns, control covariates
   (price, promotions, macro demand, holidays), missingness, and strict
   chronological train/holdout boundaries.
2. **Declare causal assumptions.** Distinguish confounders (must include or
   account for) from mediators (e.g., upper-funnel to lower-funnel search) and
   colliders. Use `pymc-marketing-causal` when structuring DAGs or testing
   discovery.
3. **Specify transformations, validate saturation form, and set priors in business units.** Choose adstock
   (`GeometricAdstock`, `WeibullCDFAdstock`, `DelayedAdstock`) with `l_max`
   matched to cadence and domain carryover, and saturation (`LogisticSaturation`,
   `HillSaturation`, `MichaelisMentenSaturation`) scaled to normalized spend.
   Validate the saturation functional form against chronological holdout fit
   and lift-test calibration rather than hard-coding one curve blindly—curvature
   and inflection assumptions shift ROAS/mROAS materially. When time-ordered
   residuals (by geo or segment when multidimensional) reveal smooth
   multi-quarter or multi-year baseline drift beyond fixed annual seasonality,
   model baseline evolution with a smooth time-varying intercept
   (`time_varying_intercept` / HSGP / low-frequency basis) rather than forcing a
   rigid linear trend across turning points; keep GP lengthscale and amplitude
   priors tight enough to avoid absorbing static media signal, and note that
   stationary GPs revert toward their prior mean beyond the training window.
   Configure priors explicitly via `Prior(...)` rather than trusting defaults
   blindly.
4. **Check prior predictive plausibility.** Run `mmm.sample_prior_predictive(...)`
   inside the reproducible pipeline script before fitting; inspect implied
   baseline vs media share, response scales, and channel ROAS distributions, and
   persist `prior_predictive` in the saved `inference.nc` DataTree.
5. **Fit, control artifact size, and diagnose thoroughly.** Run genuine PyMC MCMC
   (never ad-hoc quadrature or hand-rolled SciPy substitutes) starting reportable
   fits at `draws=1000, tune=1000, chains=4` with `nuts_sampler="nutpie"` (when
   installed and compatible) and `save_warmup=False`, increasing draws only if
   ESS/MCSE requires it so multidimensional `MMM` `inference.nc` artifacts stay fast
   and compact instead of bloating to `60+ MiB`. Pass an explicit `random_seed`,
   save raw inference data before postprocessing, run
   `mmm.sample_posterior_predictive(...)` inside the pipeline script so
   `prior_predictive`, `posterior_predictive`, and `sample_stats` are persisted
   in `inference.nc` (not only in throwaway commands), and audit divergences, rank
   R-hat (`< 1.01`), bulk/tail ESS (`>= 400`), MCSE, and time-ordered residual
   drift / posterior predictive fit (via `mmm.idata["sample_stats"]` /
   `mmm.idata["posterior"]`, where `mmm.idata` is an `xarray.DataTree`).
6. **Calibrate with experiments when available.** Incorporate geo/conversion
   lift tests via `add_lift_test_measurements` to anchor observational
   attribution against experimental incrementality, and compare pre- vs
   post-calibration posteriors.
7. **Optimize budgets under uncertainty.** Use `BudgetOptimizer` with explicit
   total budget, realistic per-channel min/max bounds (avoiding extreme
   extrapolation beyond observed spend), and a declared risk/utility objective
   that propagates posterior draws.
8. **Persist reproducibly.** Use native `mmm.save(...)` / `MMM.load(...)` for
   model restoration; use `pymc-mlflow` (when `pymc-mlops` is installed) for
   MLflow experiment tracking and artifact governance.

## References

Read only the 1–2 reference files directly needed for the task; do not
exhaustively read sibling references or cross-skills unless the task
specifically requires them:

- [MMM specification, multidimensional models, and priors](references/mmm-modeling.md)
- [Lift-test calibration, attribution, and BudgetOptimizer](references/budget-optimization-and-calibration.md)

Cross-skills (load only when specifically needed):
- Causal DAGs and discovery: `pymc-marketing-causal`
- MLflow tracking and MMM persistence caveats: `pymc-mlflow`
- Complex MCMC diagnostics and LOO/PPC checks: `arviz-diagnostics`
