---
description: Audit a PyMC-Marketing MMM pipeline across data, causal structure, priors, diagnostics, lift tests, and budget optimization.
---

# PyMC-Marketing MMM Audit

Follow `pymc-marketing-mmm`, `pymc-marketing-causal` (and `arviz-diagnostics` when `pymc-core` is installed) to audit `$ARGUMENTS`:

1. **Environment & API version:** Check installed `pymc-marketing`, `pymc`, and `arviz` versions and whether standard or multidimensional `MMM` is in use.
2. **Data & temporal integrity:** Check cadence (weekly/daily), missing dates, channel spend scaling, target/media alignment, and train/holdout splits without future leakage.
3. **Causal structure:** Verify confounders (seasonality, price/promos, demand shocks) vs mediators/colliders; note any unmeasured endogeneity.
4. **Adstock & saturation priors:** Check carryover decay/l_max bounds, saturation half-saturation scale relative to observed spend, and prior predictive channel share plausibility.
5. **Inference & calibration:** Inspect divergences, rank R-hat, bulk/tail ESS, posterior predictive fit, and whether lift-test measurements (`add_lift_test_measurements`) calibrate observational ROAS.
6. **Budget optimization sanity:** Verify spend bounds, total budget constraints, risk/utility specification, and that optimized allocations stay within supported spend extrapolation limits.
