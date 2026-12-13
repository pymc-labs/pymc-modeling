# MMM Specification, Multidimensional Models, and Priors

Inspect the installed release before choosing between the classic and
multidimensional MMM APIs:

```python
from importlib.metadata import version
import inspect
import pymc_marketing
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

print("pymc-marketing:", version("pymc-marketing"))
print(inspect.signature(MMM.__init__))
```

## Choose standard vs multidimensional MMM

| Scenario | Recommended structure | Key considerations |
|---|---|---|
| Single market/KPI, moderate channel count | Standard `MMM` (`pymc_marketing.mmm.MMM`) | Simpler geometry; verify collinearity across channels and controls. |
| Multiple geos, brands, or product lines | Unified `MMM` (`pymc_marketing.mmm.MMM` with `dims=("geo",)` or similar; `pymc_marketing.mmm.multidimensional.MMM` is deprecated with `FutureWarning` in 1.5+) | Enables partial pooling across geos/segments via hierarchical `Prior(..., dims=...)`; inspect non-centering and group-level variance priors carefully. |
| Upper-to-lower funnel or media interactions | Multidimensional `MMM` with explicit funnel structure, `pymc_marketing.mmm.mediation`, or `causal_graphical_model` | Avoid putting a downstream mediator (e.g., branded search) as a naive control when estimating total upper-funnel media effect. |
| Seasonality or drifting media efficiency | Fourier seasonality (`yearly_seasonality`) and/or HSGP time-varying intercept/media (`time_varying_intercept`, `time_varying_media`) | Keep HSGP lengthscale and amplitude priors tight enough that TVP does not absorb all static media signal. |

## Transformation and prior hygiene

### Adstock (`l_max` and decay)
- `l_max` is measured in **observation periods** (weeks for weekly data, days for daily data). Setting `l_max=8` means 8 weeks on weekly data but only 8 days on daily data.
- `GeometricAdstock(l_max=...)`: single decay parameter `alpha` in `(0, 1)`; good default for monotonic decay.
- `DelayedAdstock` / `WeibullCDFAdstock` / `WeibullPDFAdstock`: allow delayed peak effects (e.g., brand TV), at the cost of stronger parameter coupling—tighten priors and check trace/pair plots for ridges; verify `normalize` behavior when changing adstock kernels (`PyMC-Marketing 1.3+`).
- `NoAdstock`: explicit zero-carryover baseline for channels without lagged carryover (`1.3+`).

### Saturation & Spend Scaling
- PyMC-Marketing internally scales channel spend (typically max-abs scaling) and target values (`target_scale` / `channel_scale`). Always verify whether a prior on saturation slope (`lam` / `beta`) is defined on **scaled** or **original** units before interpreting it.
- **Validate saturation functional form rather than hard-coding one curve:** Compare candidate curves (`LogisticSaturation`, `HillSaturation`, `MichaelisMentenSaturation`) against chronological holdout predictive fit and lift-test calibration before locking in attribution. `LogisticSaturation` is strictly concave (no S-curve inflection), whereas `HillSaturation` accommodates S-shaped threshold behavior and `MichaelisMentenSaturation` parameterizes half-saturation directly; the wrong functional form can bias ROAS and mROAS substantially.
- Check saturation curves across the observed spend range `[0, max_spend]` during prior predictive checks: if curves saturate immediately at 5% of typical spend or remain strictly linear past 5x typical spend, revisit `lam` priors.

### Hierarchical & Control Priors
- Use `pymc_extras.prior.Prior` (re-exported by `pymc_marketing.prior.Prior` in 1.x) for structured hierarchical priors:
  - Prefer non-centered parameterizations (`centered=False`) when pooling across few geos or noisy channels.
  - Constrain media effectiveness coefficients (`saturation_beta`) to be positive (e.g., `HalfNormal`, `LogNormal`, or `Gamma`) when domain knowledge rules out negative media lift, while leaving price/control coefficients unconstrained (`Normal`) unless sign is structurally guaranteed.

## Prior Predictive & Fit Checklist

1. Build the model (`mmm.build_model(X, y)`) and inspect `mmm.model` graph and `coords`/`dims`.
2. Run `mmm.sample_prior_predictive(X, y, samples=..., random_seed=...)` and verify:
   - Predicted target scale overlaps plausible revenue/conversions without extreme orders-of-magnitude blowups.
   - Implied media contribution share is scientifically credible (e.g., not 95% paid media when organic baseline is known to be substantial).
3. Fit with `mmm.fit(X, y, draws=1000, tune=1000, chains=4, nuts_sampler="nutpie", save_warmup=False, random_seed=...)` (falling back to `"pymc"` if `nutpie` is absent). Start reportable fits at `draws=1000, tune=1000, chains=4` with `save_warmup=False`—increasing draws only if ESS/MCSE requires it—so multidimensional `MMM` `inference.nc` files stay fast and compact instead of bloating to `60+ MiB`.
4. Persist immediately via `mmm.save("mmm_fit.nc")` (verify `h5netcdf` is installed) before running heavy postprocessing.
5. Check diagnostics on `mmm.idata` (an `xarray.DataTree`) via `mmm.idata["sample_stats"]` and `mmm.idata["posterior"]`: zero unresolved divergences, rank R-hat `< 1.01`, adequate bulk/tail ESS, and posterior predictive tracking of seasonal peaks and baseline trends.
