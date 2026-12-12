# CausalPy Designs, Backends, and Sensitivity Checks

## Verifying Installed Models and Signatures

```python
import inspect
import causalpy as cp

print("causalpy:", cp.__version__)
print("PyMC models:", [n for n in dir(cp.pymc_models) if not n.startswith("_")])
print(inspect.signature(cp.SyntheticControl.__init__))
```

## Design-Specific Guidance & Pitfalls

### Synthetic Control (`cp.SyntheticControl`)
- Uses `cp.pymc_models.WeightedSumFitter` (Dirichlet weights on donors summing to 1, non-negative, no intercept by default) to prevent wild extrapolation.
- **Donor pool hygiene:** Exclude units that received the treatment, experienced major idiosyncratic shocks, or suffered spillover/cannibalization from the treated unit.
- **Pre-period fit & convex-hull audit:** Inspect `result.plot()` and pre-intervention `R^2` on the standard no-intercept simplex Synthetic Control fit first. Do **not** add an intercept or differential linear trend to Synthetic Control when auditing convex-hull support: adding an intercept or trend masks genuine level and trend violations and fabricates an artificially high pre-period `R^2`. If the treated unit lies outside the donor convex hull or fails pre-period fit under simplex weights, declare Synthetic Control identification violated rather than hiding the misfit behind an intercept or trend.
- **Weight concentration & leave-one-out:** Inspect posterior donor weights (`beta`); re-fit dropping the highest-weight donor to verify conclusions do not rest on a single control unit.

### Difference-in-Differences (`cp.DifferenceInDifferences`)
- Standard formula: `"y ~ 1 + group * post_treatment"` (or unit + time fixed effects for panel data).
- **Parallel trends audit:** Always plot pre-treatment trajectories for treated and control groups and test pre-period event-study / differential-slope terms. Passing a pre-trend test does not prove parallel trends post-treatment, but failing one strongly invalidates naive DiD.
- **Staggered adoption caution:** Standard two-way fixed effects (TWFE) DiD can be biased under staggered treatment timing with heterogeneous dynamic effects; check whether cohort-specific / Callaway–Sant'Anna-style decomposition is needed.

### Interrupted Time Series (`cp.InterruptedTimeSeries`)
- Include trend and seasonal terms (`t`, Fourier/calendar indicators, exogenous control series) in the formula so seasonal turns are not mistaken for treatment lift.
- Inspect residual autocorrelation (`ACF`/`PACF`) in the pre-period; strongly autocorrelated residuals underestimate posterior uncertainty in cumulative impact unless modeled (e.g., AR errors or state-space structure via `pymc-extras`).

### Regression Discontinuity (`cp.RegressionDiscontinuity`)
- Check running-variable density around `treatment_threshold` (McCrary-style sorting/bunching check) and covariate balance at the cutoff.
- Compare local linear vs polynomial specifications and multiple bandwidths (`epsilon` / window around threshold); avoid high-degree global polynomials (Gelman & Imbens caution).

## Placebo & Robustness Protocol

Before presenting a causal effect as actionable:
1. **In-time placebo:** Truncate data to the pre-period only, set a fake treatment date midway through, and verify posterior cumulative impact spans zero.
2. **In-space placebo (Synthetic Control / panel):** Permute treatment across untreated donor units and compare the treated unit's post/pre RMSPE ratio against the placebo distribution.
3. **Fast multi-refit sampling & MCMC health:** Pass `sample_kwargs={"nuts_sampler": "nutpie", "random_seed": ..., "draws": ..., "tune": ..., "chains": ...}` whenever `nutpie` is installed (default PyMC 5 NUTS is dramatically slower across multi-refit Synthetic Control / DiD + placebo loops). Verify zero unresolved divergences, rank R-hat `< 1.01`, and sufficient ESS; check `arviz.__version__` and use `result.idata.sample_stats` / `result.idata.posterior` on ArviZ `0.23.x` `InferenceData` (bracket indexing only on ArviZ `1.x` `DataTree`).

### Saving `nutpie` `InferenceData` on ArviZ `0.23.x`

`nutpie` attaches nested dict metadata into `idata.attrs` / `sample_stats.attrs`, which causes `idata.to_netcdf(...)` to fail on ArviZ `0.23.x`. Stringify or drop non-scalar dict/list attrs before saving:

```python
import json
def sanitize_idata_attrs(idata):
    for obj in [idata, *(getattr(idata, g) for g in idata.groups())]:
        if hasattr(obj, "attrs"):
            obj.attrs = {k: json.dumps(v, default=str) if isinstance(v, (dict, list)) else v for k, v in obj.attrs.items()}
    return idata
```
