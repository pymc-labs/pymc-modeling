---
name: pymc-marketing-clv
description: >-
  Model Customer Lifetime Value (CLV), customer retention, and product adoption
  with PyMC-Marketing. Use for Buy-Till-You-Die models (BetaGeoModel BG/NBD,
  ModifiedBetaGeoModel MBG/NBD, ParetoNBDModel), GammaGammaModel monetary value,
  ShiftedBetaGeoModelIndividual contractual retention with cohorts/covariates,
  BassModel diffusion, RFM preparation, and holdout calibration.
---

# PyMC-Marketing: Customer Lifetime Value (CLV) & Diffusion

Match the customer relationship structure (non-contractual vs contractual,
continuous vs discrete time) to the appropriate probabilistic model, validate
strictly on temporal holdouts, and report posterior uncertainty.

## Resolve compatibility first

Inspect installed `pymc-marketing`, `pymc`, and `arviz` versions and class
signatures (`inspect.signature(BetaGeoModel)`) before running code. Do not
mutate the consuming environment without user confirmation.

## Choose the right model family

| Setting | Model class (`pymc_marketing.clv`) | Core assumptions |
|---|---|---|
| Non-contractual, continuous repeat purchases, unobserved churn | `BetaGeoModel` (BG/NBD) | Churn happens only immediately after a purchase (`p` geometric); fast and standard baseline. |
| Non-contractual, churn possible at/after first transaction (including zero-repeat customers) | `ModifiedBetaGeoModel` (MBG/NBD) | Relaxes BG/NBD's assumption that customers cannot churn before their first repeat purchase. |
| Non-contractual, churn happens continuously at any time (even while inactive) | `ParetoNBDModel` | Exponential lifetime independent of purchase timing; more flexible than BG/NBD, heavier logp computation. |
| Monetary value per transaction | `GammaGammaModel` / `GammaGammaModelIndividual` | Models average order value for customers with `frequency > 0`; requires checking independence between frequency and monetary value. |
| Contractual / subscription discrete-time retention | `ShiftedBetaGeoModelIndividual` | Observed churn at discrete billing periods; supports customer/cohort covariates. |
| Aggregate new-product adoption / market growth | `BassModel` (`pymc_marketing.bass`) | Innovation (`p`), imitation (`q`), and market potential (`m`) diffusion curves over time. |

## Workflow

1. **Validate transaction & cohort integrity.** Deduplicate same-period events
   according to the chosen time unit (`time_unit="D"` or `"W"`), remove negative
   returns or model refunds explicitly, and verify observation end date `T`.
2. **Split chronologically before summarizing.** Use `rfm_train_test_split`
   (never random row splits) to separate calibration and holdout windows so
   predictive performance is audited out of time.
3. **Check model assumptions before combining.** Before pairing a BTYD frequency
   model with `GammaGammaModel`, compute the empirical correlation between
   `frequency` and `monetary_value` (only `frequency > 0`, `monetary_value > 0`).
   Strong correlation violates standard Gamma-Gamma independence.
4. **Fit and diagnose.** Prefer genuine MCMC (`method="mcmc"`,
   `nuts_sampler="nutpie"` when installed and compatible, 4+ chains, explicit
   `random_seed`, preserving `sample_stats`) for reportable uncertainty rather
   than substituting ad-hoc quadrature or hand-rolled SciPy samplers; use MAP
   (`method="map"`) only for fast exploratory prototyping or large-N sanity
   checks and label it explicitly as point-only. Access ArviZ 1.x `DataTree`
   groups via bracket indexing (`dt["posterior"]`, `dt["sample_stats"]["diverging"]`)
   and verify 0 unresolved divergences, rank R-hat `< 1.01`, bulk/tail ESS
   `>= 400`, and estimand MCSE; consult `arviz-diagnostics` for convergence
   failures, LOO/ELPD/Pareto-k, or detailed calibration.
5. **Validate on holdout and persist predictive checks.** Run prior predictive
   and posterior predictive checks inside the reproducible pipeline script and
   persist `prior_predictive` and `posterior_predictive` groups into the saved
   `inference.nc` DataTree (not only in throwaway commands); compare posterior
   predictive holdout purchases and cohort retention curves against observed
   holdout totals and frequency buckets.
6. **Report CLV honestly.** State discount rate, prediction horizon, cohort
   definition, and full posterior credible intervals for individual and
   cohort-level expected purchases, probability alive, and CLV.

## References

Read only the 1 reference file directly needed for the task; do not exhaustively
read sibling references:

- [Non-contractual BTYD & Gamma-Gamma workflows](references/btyd-models.md)
- [Contractual sBG retention & Bass diffusion](references/contractual-and-diffusion.md)
