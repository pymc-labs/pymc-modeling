---
description: Guide unit-grounded prior elicitation and prior predictive plausibility checks before fitting a PyMC model.
---

# Prior Elicitation & Predictive Check

Follow the `prior-elicitation` skill for the model or quantities in `$ARGUMENTS`:

1. **Declare estimands and units:** State the scientific quantity, support, link/transformation, reference predictor scale, and measurement units.
2. **Elicit or surface assumptions:** Ask for or document domain quantiles/bounds; label any placeholder assumptions explicitly as illustrative rather than expert judgments.
3. **Translate with PreliZ or analytic formulas:** Prefer `preliz.maxent` / `preliz.quartile` over deprecated `pm.find_constrained_prior`, and verify achieved CDFs.
4. **Simulate prior predictions:** Run `pm.sample_prior_predictive(draws=..., random_seed=...)`, inspect `prior["prior_predictive"]`, and check outcome support, conditional ranges, and extremes against domain plausibility.
5. **Plan sensitivity checks:** Propose 2–3 scientifically reasonable alternative priors (scale/tail variations) to compare on physical-scale estimands after fitting.
