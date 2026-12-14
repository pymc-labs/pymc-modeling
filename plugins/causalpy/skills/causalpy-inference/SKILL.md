---
name: causalpy-inference
description: >-
  Perform Bayesian quasi-experimental causal inference with CausalPy. Use for
  Difference-in-Differences (DiD), Synthetic Control, Interrupted Time Series
  (ITS), Regression Discontinuity (RD), Regression Kink, Instrumental Variables
  (IV), and Pre-Post/ANECOVA designs, including PyMC vs scikit-learn backends,
  identification checks, and placebo/sensitivity analyses.
---

# CausalPy: Quasi-Experimental Bayesian Causal Inference

Estimate causal treatment effects from observational and quasi-experimental
designs using `causalpy` (`import causalpy as cp`), pairing explicit
identification assumptions with full Bayesian uncertainty quantification.

## Resolve compatibility first

Inspect installed `causalpy`, `pymc`, and `arviz` versions and experiment class
signatures (`import causalpy as cp; dir(cp)`) before writing code. CausalPy
`0.9.x` pins PyMC `5.x` and ArviZ `0.23.x` (`InferenceData`, not `DataTree`), so
use ordinary `pm.Model` / `cp.pymc_models` rather than `pymc.dims`, and inspect
diagnostics via attribute access (`result.idata.sample_stats`,
`result.idata.posterior`) on ArviZ `0.x` (use bracket indexing
`result.idata["sample_stats"]` only when `arviz.__version__` is `1.x`). Do not
mutate the consuming environment without user confirmation.

## Choose the quasi-experimental design

| Assignment Mechanism / Data Structure | CausalPy Class | Key Identification Requirement |
|---|---|---|
| Treated & control groups observed pre- and post-intervention | `cp.DifferenceInDifferences` | Parallel trends in absence of treatment; no anticipation or spillover (SUTVA). |
| Single (or few) treated unit(s) + weighted donor pool of untreated units | `cp.SyntheticControl` | Weighted simplex combination of donors reproduces pre-treatment trajectory without overfitting; donors unaffected by treatment. |
| Single time series before & after an intervention (with optional controls/seasonality) | `cp.InterruptedTimeSeries` | No concurrent confounding shocks at treatment time; pre-period trend/seasonality extrapolates cleanly. |
| Treatment assigned by threshold on continuous running variable | `cp.RegressionDiscontinuity` / `cp.RegressionKink` | Continuity of potential outcomes at cutoff; no manipulation/sorting across threshold; bandwidth sensitivity checked. |
| Endogenous treatment with valid external instrument | `cp.InstrumentalVariable` | Instrument relevance (strong first stage), exclusion restriction, monotonicity (LATE). |
| Non-equivalent group pre-post comparison | `cp.PrePostNEGD` | Functional form and baseline covariate adjustment capture selection bias. |

## Workflow

1. **State the estimand and assignment mechanism.** Define ATT / LATE /
   cumulative post-period impact, unit of analysis, treatment onset, and donor
   or control eligibility before fitting.
2. **Choose backend and sampler deliberately.** Prefer Bayesian PyMC models
   (`cp.pymc_models.LinearRegression`, `cp.pymc_models.WeightedSumFitter`,
   `cp.pymc_models.InstrumentalVariableRegression`, etc.) when full posterior
   credible intervals and priors are desired; use scikit-learn OLS/Ridge
   backends only for rapid prototyping or explicit frequentist benchmarks.
   Pass `"nuts_sampler": "nutpie"` in `sample_kwargs` whenever `nutpie` is
   installed—especially for multi-refit Synthetic Control / DiD + placebo loops,
   where default PyMC 5 NUTS is dramatically slower.
3. **Check pre-intervention fit and diagnostics.** Check `arviz.__version__`:
   on CausalPy `0.9.x` (ArviZ `0.23.x` `InferenceData`), inspect
   `result.idata.sample_stats` and `result.idata.posterior` (use bracket
   indexing `result.idata["sample_stats"]` / `result.idata["posterior"]` only
   on ArviZ `1.x` `DataTree`). Audit divergences, rank R-hat, bulk/tail ESS,
   pre-treatment residual plots, and Bayesian `R^2` (bad pre-period fit
   invalidates the counterfactual!).
4. **Run placebo and sensitivity tests.** Execute in-time placebo (fake earlier
   treatment date), in-space placebo (assigning treatment to donor units),
   leave-one-donor-out, or bandwidth sensitivity checks before making causal
   claims. Keep `"nuts_sampler": "nutpie"` in `sample_kwargs` across every
   placebo refit when installed.
5. **Save `nutpie` output safely on ArviZ `0.23.x`.** `nutpie` attaches nested
   dict metadata to `idata.attrs` / `sample_stats.attrs`, which causes
   `idata.to_netcdf(...)` to fail on ArviZ `0.23.x`. Sanitize non-scalar dict
   attrs before saving:
   ```python
   import json
   def sanitize_idata_attrs(idata):
       for obj in [idata, *(getattr(idata, g) for g in idata.groups())]:
           if hasattr(obj, "attrs"):
               obj.attrs = {k: json.dumps(v, default=str) if isinstance(v, (dict, list)) else v for k, v in obj.attrs.items()}
       return idata
   ```
6. **Report effects with uncertainty and caveats.** Present posterior intervals
   for period-by-period and cumulative causal impact alongside explicit threats
   to internal and external validity.

## References

Read the reference only when you need design-specific pitfalls (convex-hull
checks, staggered DiD, RD bandwidths) or the full placebo checklist:

- [CausalPy designs, PyMC models, and placebo sensitivity checks](references/causalpy-workflows.md)
