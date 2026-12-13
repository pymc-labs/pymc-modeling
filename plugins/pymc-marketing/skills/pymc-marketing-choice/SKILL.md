---
name: pymc-marketing-choice
description: >-
  Model customer discrete choice, demand estimation, and new-product
  incrementality with PyMC-Marketing customer_choice. Use for Multinomial Logit
  (MNLogit), Nested Logit, Mixed Logit, MaxDiff, Consideration Set models,
  Bayesian BLP aggregate market-share demand, and MVITS (Multivariate
  Interrupted Time Series) for product launch lift and cannibalization.
---

# PyMC-Marketing: Customer Choice & Product Incrementality

Estimate customer preference structure, substitution patterns, price
elasticities, and new-product cannibalization using `pymc_marketing.customer_choice`.

## Resolve compatibility first

`pymc_marketing.customer_choice` evolves actively across PyMC-Marketing 1.x
releases. Always inspect available classes and signatures in the installed
environment (`import pymc_marketing.customer_choice as cc; dir(cc)`) before
selecting constructors and method names.

## Choose the right model

| Question | Model family | Key consideration |
|---|---|---|
| Individual-level choice across mutually exclusive alternatives, proportional substitution acceptable | `MNLogit` (Multinomial Logit) | Assumes Independence of Irrelevant Alternatives (IIA); fast baseline. |
| Alternatives cluster into correlated nests (e.g., brand or format tiers) | `NestedLogit` | Relaxes IIA across nests; check inclusive-value / dissimilarity parameter bounds (`0 < lambda <= 1`). |
| Heterogeneous customer tastes or panel repeated choices | `MixedLogit` | Random coefficients capture taste heterogeneity and realistic cross-elasticities; check non-centering and Monte Carlo integration draws. |
| Best-Worst Scaling surveys | `MaxDiff` | Models best and worst selections jointly on a latent utility scale. |
| Two-stage awareness/consideration + choice | `ConsiderationSet` / consideration mixed logit | Separates non-consideration from low utility; verify identification of screening vs choice covariates. |
| Aggregate market shares with price endogeneity & unobserved product quality | Bayesian `BLP` | Handles aggregate share inversion and instrumental variables for endogenous prices. |
| New product launch incrementality & cannibalization from sales time series | `MVITS` (`MultivariateInterruptedTimeSeries`) | Estimates counterfactual sales of incumbent products to separate net market expansion from cannibalization. |

## Workflow

1. **Verify choice-set structure and identification.** Confirm long vs wide
   format required by the class, reference/outside-option normalization (one
   alternative's intercept/utility must be fixed for identification), and
   attribute scaling (especially price).
2. **Test substitution assumptions.** Start with `MNLogit` as a baseline, then
   test whether `NestedLogit` or `MixedLogit` is warranted when products have
   asymmetric similarity or repeat-choice panel structure.
3. **Check prior predictive shares & elasticities.** Simulate prior choice
   probabilities inside the reproducible pipeline script before fitting to ensure
   priors do not force degenerate 0/1 choice probabilities, and persist
   `prior_predictive` into the saved `inference.nc` DataTree.
4. **Fit and diagnose.** Fit via genuine PyMC MCMC (`nuts_sampler="nutpie"` when
   installed and compatible, 4+ chains, explicit `random_seed`, preserving
   `sample_stats`) rather than substituting ad-hoc quadrature or hand-rolled
   SciPy samplers. Run posterior predictive checks inside the pipeline script
   and persist `posterior_predictive` into `inference.nc` (not only in
   throwaway commands). Access ArviZ 1.x `DataTree` groups via bracket indexing
   (`dt["posterior"]`, `dt["sample_stats"]["diverging"]`) and verify 0 unresolved
   divergences, rank R-hat `< 1.01`, bulk/tail ESS `>= 400`, and estimand MCSE;
   consult `arviz-diagnostics` for convergence failures, LOO/ELPD/Pareto-k, or
   detailed calibration. Watch for identification ridges in nested dissimilarity
   parameters and random-coefficient scales.
5. **Compute counterfactuals with uncertainty.** Evaluate market-share shifts,
   own/cross price elasticities, willingness-to-pay (WTP = `-beta_attr / beta_price`,
   checking posterior support of `beta_price` away from zero!), or MV-ITS net
   incrementality across full posterior draws. For MV-ITS, audit pre-launch
   anomalies and align the observation model with the intended normal-baseline
   versus shock-inclusive counterfactual estimand.

## References

Read only the 1 reference file directly needed for the task; do not exhaustively
read sibling references:

- [Discrete choice models (MNLogit, Nested, Mixed, MaxDiff, BLP)](references/discrete-choice.md)
- [Product incrementality and cannibalization (MV-ITS)](references/product-incrementality.md)
