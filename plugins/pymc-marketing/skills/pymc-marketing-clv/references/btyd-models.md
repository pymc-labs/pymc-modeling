# Non-Contractual BTYD and Gamma-Gamma Workflows

## RFM Data Preparation and Holdout Splitting

Use `pymc_marketing.clv.utils` utilities (`rfm_summary`, `rfm_train_test_split`)
rather than hand-rolling RFM aggregations, which commonly miscount the first
transaction:

- **`frequency`**: number of **repeat** purchases (total transactions minus 1). A customer with 1 purchase has `frequency == 0`.
- **`recency`**: elapsed time between the customer's **first** and **most recent** purchase (`0 <= recency <= T`). A customer with `frequency == 0` MUST have `recency == 0`.
- **`T`**: customer age — elapsed time between the customer's first purchase and the end of the calibration period.
- **`monetary_value`**: average spend across **repeat** transactions (`frequency > 0`). Exclude the initial transaction when fitting `GammaGammaModel` per standard Fader–Hardie convention unless explicitly modeling all orders.

```python
from pymc_marketing.clv.utils import rfm_train_test_split

rfm_df = rfm_train_test_split(
    transactions=tx_df,
    customer_id_col="customer_id",
    datetime_col="order_date",
    train_period_end="2025-06-30",
    test_period_end="2025-12-31",
    monetary_value_col="revenue",
    time_unit="W",
)
```

Verify invariants before fitting:
1. `(rfm_df["recency"] <= rfm_df["T"]).all()`
2. `(rfm_df.loc[rfm_df["frequency"] == 0, "recency"] == 0).all()`
3. No missing `customer_id` or NaN/negative `T`.

## Fitting and Comparing BTYD Models

- **Baseline (`BetaGeoModel`):** Fast log-likelihood, strong starting point. Check `expected_purchases`, `expected_probability_alive`, and `expected_purchases_new_customer`.
- **Zero-repeat sensitivity (`ModifiedBetaGeoModel`):** Compare against BG/NBD when many customers make a single purchase and never return; MBG/NBD allows dropout at `t = 0`.
- **Continuous-time dropout (`ParetoNBDModel`):** Use when customers can churn continuously unrelated to purchase events (or when BG/NBD underpredicts/overpredicts long-inactive cohorts). Monitor sampling time and numerical stability on very large `frequency` counts; consider `nutpie` if compatible.
- **Covariates:** Check `model_config` / `covariate_cols` support in the installed version (`help(BetaGeoModel)`) for time-invariant purchase-rate or dropout-rate covariates; standardize continuous covariates before fitting.

## Combining with `GammaGammaModel`

1. Filter to `returning = rfm_df.query("frequency > 0 and monetary_value > 0")`.
2. Check Spearman/Pearson correlation between `frequency` and `monetary_value`. If strongly correlated (e.g., `|r| > 0.25`), report the assumption violation or stratify by segment/covariates rather than blindly reporting pooled CLV.
3. Fit `GammaGammaModel(data=returning)` with MCMC (`random_seed=...`) and inspect `p`, `q`, `v` posteriors (`q > 1` is required for finite expected spend—check posterior mass near `q = 1`!).
4. Compute discounted CLV (`expected_customer_lifetime_value(transaction_model=bgf, ...)`), explicitly declaring `time` (horizon in periods), `freq`, and `discount_rate`.

## Validation Checklist

- **Calibration-period PPC:** Compare simulated vs actual frequency histogram (0, 1, 2, ..., 10+ repeats).
- **Holdout tracking:** Group customers by calibration `frequency` (0, 1, 2, ...) and compare mean predicted vs observed `test_purchases` along with posterior predictive intervals.
- **MCMC vs MAP:** Never report MAP estimates as posterior intervals. If `N` is very large (hundreds of thousands of customers), test MCMC on a stratified cohort sample or use `ParetoNBD`/`BG/NBD` summarized inputs where supported, documenting any approximation.
