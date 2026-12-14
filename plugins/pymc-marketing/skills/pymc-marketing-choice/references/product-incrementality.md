# Product Incrementality and Cannibalization (`MVITS`)

`MVITS` (Multivariate Interrupted Time Series in
`pymc_marketing.customer_choice`) evaluates the causal effect of introducing a
new product into an existing product portfolio by modeling incumbent products
jointly before and after the launch date.

## Saturated vs Unsaturated Markets

- **Saturated market:** Total category volume is constrained; new-product sales primarily cannibalize existing SKUs.
- **Unsaturated market:** New product can both **expand total category demand** (net incremental lift) and **cannibalize** incumbent products.
- Explicitly check which regime your business setting reflects and verify how the installed `MVITS` class encodes category total vs incumbent counterfactuals (`inspect.signature(MVITS)`).

## Identification Requirements & Diagnostics

1. **Pre-intervention fit quality:** MV-ITS relies on extrapolating the pre-launch incumbent trajectory (trend, seasonality, covariates) into the post-launch period to construct counterfactual incumbent sales. If pre-launch posterior predictive checks show systematic misfit or unmodeled seasonality, post-launch cannibalization estimates will be biased.
2. **Confounding shocks at launch:** Concurrent price promotions, distribution changes, or competitor launches coinciding with the treatment date confound causal attribution. Include known exogenous controls where valid and state remaining threats explicitly.
3. **Decompose effects clearly:**
   - **Observed new-product sales**
   - **Estimated cannibalization** (counterfactual incumbent sales minus observed incumbent sales, summed across incumbents)
   - **Net incremental sales** (new-product sales minus cannibalization)
   - Report posterior credible intervals for both SKU-level cannibalization and portfolio-level net lift.
4. **Placebo checks:** Run an **in-time placebo** by setting a fake launch date earlier in the pre-intervention period; estimated "cannibalization" on the placebo window should be consistent with zero.
5. **MCMC health:** Verify 0 unresolved divergences, rank R-hat `< 1.01`, bulk/tail ESS `>= 400`, and estimand MCSE via ArviZ 1.x `DataTree` bracket access (`dt["sample_stats"]["diverging"]`, `dt["posterior"]`); consult `arviz-diagnostics` for convergence failures, LOO/ELPD/Pareto-k, or detailed calibration.

## Pre-Launch Anomalies and Counterfactual Estimands

Inspect pre-launch residuals for unusual pre-launch spikes or portfolio-wide shocks before extrapolating counterfactual sales, and declare explicitly how those shocks relate to the target counterfactual estimand:

1. **Known exogenous events** (holidays, outages, promotions): include explicit event covariates or indicators in both pre- and post-launch periods.
2. **One-off pre-launch anomalies excluded from the normal-baseline counterfactual:** downweight isolated spikes with a symmetric heavy-tailed observation model (`StudentT` in `MVITS.model_config["likelihood"]`, or a custom PyMC multivariate scale-mixture model when correlated cross-SKU shocks are needed, since `MVITS` models independent per-SKU likelihoods) or explicit pre-launch anomaly indicators so they neither pull baseline level/trend estimates nor distort normal-baseline post-launch counterfactuals.
3. **Recurring process shocks included in the counterfactual estimand:** declare that explicitly and verify that shock rate and magnitude are identifiable before simulating shock-inclusive counterfactuals; conflating a shock-inclusive predictive distribution with a normal-baseline counterfactual shifts cumulative counterfactual totals and biases estimated cannibalization and net incremental lift.

**PyMC-Marketing 1.5 API note:** `MVITS.default_model_config` uses a light-tailed `TruncatedNormal(lower=0)` likelihood. `inform_default_prior()` requires the default `Normal` intercept and `HalfNormal` `sigma` priors and never populates extra parameters such as `StudentT`'s `nu`; supply explicit priors in `model_config` when customizing the likelihood.
