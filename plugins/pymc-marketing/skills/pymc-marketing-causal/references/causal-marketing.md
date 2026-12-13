# Causal DAGs, TBFPC Discovery, and Marketing Endogeneity

## Encoding a Causal DAG in PyMC-Marketing MMM

Verify exact class/argument names in the installed version:

```python
import inspect
from pymc_marketing.mmm.causal import CausalGraphicalModel

print(inspect.signature(CausalGraphicalModel))
```

Key checks when supplying a `causal_graphical_model` to `MMM`:
- **Acyclicity & temporal order:** Marketing dynamics flow forward in time; avoid instantaneous cycles (e.g., `Sales <-> PaidSearch`). Represent feedback across periods via explicit lagged structure rather than cyclic edges.
- **Minimal adjustment set:** Inspect `cgm.minimal_adjustment_set` to see which control variables are strictly required to identify the treatment-to-outcome path and which variables (mediators/colliders/descendants of outcome) are excluded.
- **Funnel mediation (e.g., Brand TV → Branded Search → Sales):**
  - Including `BrandedSearch` as a flat control alongside `TV` estimates only the **direct** effect of TV, stripping out TV's indirect lift through search and over-crediting search.
  - Either omit the mediator when targeting total TV effect (and document that search is downstream), or fit an explicit multi-equation / multidimensional funnel model (`PyMC-Marketing 1.4+` supports causal DAG / `TBFPC` checks alongside multidimensional funnel structures) that separates direct and mediated paths.

## Target-First Bayes Factor PC (`TBFPC`)

`TBFPC` in `pymc_marketing.causal` discovers candidate causal relationships
around a declared target variable using conditional independence tests based
on Bayes factors:

- **Use `TBFPC` to:**
  - Audit whether assumed controls are genuinely associated with both media and target.
  - Detect unexpected conditional dependencies (e.g., strong coupling between two media channels or between promo pricing and spend).
- **Do NOT treat `TBFPC` output as proof of causality:**
  - **Hidden confounders:** Unmeasured demand shocks (weather, competitor stockouts, viral PR) violate causal sufficiency and can orient spurious edges.
  - **Autocorrelation & trends:** Raw non-stationary time series produce inflated Bayes factors; detrend/deseasonalize or account for temporal lags before running conditional independence tests.
  - **Threshold sensitivity:** Vary the Bayes factor significance threshold (`bf_thresh`) and report which edges are stable vs fragile.

## Handling Endogeneity in Practice

| Endogeneity Source | Failure Mode | Mitigation |
|---|---|---|
| Demand-driven spend (spending more in peak weeks) | Inflates media ROAS, understates baseline/seasonality | Include seasonality/demand controls (e.g., organic demand proxies, macro indices) + calibrate with geo/lift tests. |
| Promotional pricing bundled with media | Confounds price elasticity with ad lift | Include price/discount controls explicitly; avoid attributing promo spikes solely to concurrent media. |
| Always-on search harvesting organic intent | Over-credits lower-funnel paid search | Use holdout/incrementality experiments (`add_lift_test_measurements`) or explicit funnel modeling. |
| Unmeasured competitor actions | Residual autocorrelation and biased elasticities | Inspect residual ACF/PACF, add competitor share/price proxies if available, and widen decision uncertainty. |
