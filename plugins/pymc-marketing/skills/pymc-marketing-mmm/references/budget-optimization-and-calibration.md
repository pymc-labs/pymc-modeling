# Lift-Test Calibration, Attribution, and Budget Optimization

Observational MMM data often suffers from spend multicollinearity,
always-on channels with low variance, and budget-allocation endogeneity
(spending more during high-demand seasons). Treat uncalibrated observational
ROAS as hypothesis-generating until triangulated with experiments or domain
constraints.

## Lift-Test Calibration

Use `mmm.add_lift_test_measurements(df_lift_test)` to incorporate randomized
geo-experiments, conversion lift studies, or holdout tests into the likelihood:

- **Required columns (verify exact names via `help(mmm.add_lift_test_measurements)`):**
  - `channel`: exact channel name matching `channel_columns`.
  - `x`: baseline spend (on the model's spend scale/cadence).
  - `delta_x`: incremental spend change tested (`x + delta_x` vs `x`).
  - `delta_y`: measured incremental target lift over the matching cadence/unit.
  - `sigma`: standard error of the lift test estimate (`sigma > 0`).
  - Optional dimension columns (e.g., `geo`, `date`) for multidimensional or time-varying MMM.
- **Unit matching rule:** Ensure `x`, `delta_x`, `delta_y`, and `sigma` match the exact **temporal granularity** (e.g., weekly average spend and weekly incremental sales) and **currency/unit** of the MMM training table. Mismatched aggregation windows silently bias calibration.
- **Diagnostics after calibration:**
  - Compare posterior ROAS and saturation curves **with vs without** lift tests.
  - Large posterior tension or sudden divergences after adding lift tests indicate either unit mismatch, non-comparability of the test window, or structural misspecification (e.g., missing confounder or wrong saturation family).

## Attribution: Contributions, ROAS, and mROAS

- Distinguish **average ROAS** (total incremental contribution divided by total spend) from **marginal ROAS (mROAS)** (derivative of saturated response at current spend). Budget shifts depend on **marginal** returns, not average returns.
- Report full posterior credible intervals (e.g., 89% or 94% HDI/ETI) for channel contributions and ROAS—never rank channels by point means when intervals heavily overlap.
- Inspect posterior correlation between channel effects (`az.plot_pair` on `saturation_beta` / contributions); strong negative correlation reveals collinear channels whose individual split is poorly identified.

## Budget Optimization (`BudgetOptimizer`)

`BudgetOptimizer` allocates a fixed budget across channels (and optional
periods/geos) using the fitted MMM posterior predictive response.

### Safe Optimization Workflow

1. **Inspect API signatures** (`inspect.signature(BudgetOptimizer)` and `mmm.optimize_budget`) in the installed release.
2. **Define realistic bounds (`bounds_constraints` / `budget_bounds`):**
   - Constrain each channel near its empirically supported spend range (e.g., `±30%–50%` of historical spend unless backed by experiments). Allowing `[0, total_budget]` invites corner solutions driven by unconstrained saturation tail extrapolation.
3. **Propagate uncertainty through a utility function:**
   - Mean expected response ignores downside risk. Compare mean-maximizing allocations against risk-averse utilities (e.g., Value-at-Risk / CVaR or mean-variance utilities available in `pymc_marketing.mmm.utility`) when channel posteriors have asymmetric uncertainty.
4. **Verify optimizer convergence & sensitivity:**
   - Check `scipy.optimize` result status (`res.success`, `res.message`).
   - Run sensitivity analyses over total budget levels (response curves) and tighter/wider channel bounds.
   - Report expected incremental lift **with posterior predictive intervals** compared to the current status-quo allocation.

## Persistence & MLflow Caution

- Prefer native `mmm.save(path)` and `MMM.load(path)` for restoring full `MMM` state and running predictions/optimization.
- In PyMC-Marketing `1.2.0–1.5.0`, the built-in MLflow `pyfunc` wrapper has a known upstream limitation forwarding `original_scale`. See `pymc-mlflow` (`mmm-persistence.md`) for exact details and verified workarounds.
