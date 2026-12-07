# Contractual Retention (`sBG`) and Bass Diffusion Models

## Contractual Retention: `ShiftedBetaGeoModelIndividual`

Use `ShiftedBetaGeoModelIndividual` when churn is **explicitly observed** at
discrete renewal periods (subscriptions, memberships, annual contracts):

- **Required columns (verify via `help(ShiftedBetaGeoModelIndividual)`):**
  - `customer_id`: unique subscriber identifier.
  - `t_churn`: period when churn occurred, or the censoring time `T` if still active.
  - `T`: total observation periods for that customer cohort.
  - Optional cohort / customer covariates for heterogeneous retention.
- **Censoring discipline:** Never drop right-censored (still active) subscribers—dropping them severely underestimates retention and biases survival curves downward. Verify that `t_churn == T` properly encodes right-censored active subscribers in the installed API.
- **Cohort heterogeneity:** Plot empirical vs posterior predictive survival curves `S(t)` and retention rates `r(t)` by acquisition cohort. Rising aggregate retention over tenure is often a **selection effect** (heterogeneous churn rates across customers) captured by the Beta mixing distribution rather than individual loyalty increasing over time.
- **Holdout validation:** Train on early periods (e.g., periods `1..k`) and evaluate predicted survival over held-out renewal periods `k+1..T`.

## Product Adoption: `BassModel`

Use `pymc_marketing.bass` (`create_bass_model` / `BassModel`—verify exact
exports in the installed release) to forecast new-product adoption curves:

- **Parameters:**
  - `m`: eventual market potential (total adopters).
  - `p`: coefficient of innovation (external influence / advertising).
  - `q`: coefficient of imitation (internal word-of-mouth influence).
- **Identifiability warning (early adoption curves):** Before the adoption rate passes its **inflection peak**, `m`, `p`, and `q` are severely weakly identified—many `(m, p, q)` combinations fit an early exponential takeoff equally well!
  - Anchor `m` with informative domain priors (addressable market size) rather than vague flat priors.
  - Run prior predictive checks on cumulative adoption and peak timing before fitting.
  - Report wide, honest posterior predictive intervals for peak adoption time and total market size when data stops before the peak.
- **Model checks:** Inspect cumulative vs incremental (per-period) residual structure; autocorrelated residuals often indicate seasonality, supply constraints, or marketing shocks not captured by a pure Bass curve.
