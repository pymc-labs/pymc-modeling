---
description: Audit a quasi-experimental causal inference analysis (CausalPy / PyMC) for identification assumptions and sensitivity.
---

# Quasi-Experimental Causal Inference Audit

Follow `causalpy-inference` (and `arviz-diagnostics` when `pymc-core` is installed) to audit `$ARGUMENTS`:

1. **Estimand & design:** Confirm whether DiD, Synthetic Control, Interrupted Time Series, Regression Discontinuity, IV, or ANCOVA matches the assignment mechanism.
2. **Identification assumptions:** Check parallel trends / pre-period fit quality, no anticipation / spillover (SUTVA), donor-pool validity (Synthetic Control), bandwidth & running-variable continuity (RD), or instrument relevance/exclusion (IV).
3. **Inference diagnostics:** Verify MCMC convergence (divergences, R-hat, ESS) or backend assumptions if using a non-Bayesian estimator.
4. **Placebo & sensitivity tests:** Run or propose in-time placebo, in-space placebo (donor permutations), leave-one-donor-out, or bandwidth sensitivity checks.
5. **Honest reporting:** Report posterior credible intervals for cumulative and period-wise causal effects alongside explicit threats to validity.
