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
5. **MCMC health:** Verify divergences, rank R-hat, bulk/tail ESS, and trace plots on all structural trend/seasonality and intervention parameters via `arviz-diagnostics`.
