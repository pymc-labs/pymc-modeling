---
name: prior-elicitation
description: >-
  Elicit and check Bayesian prior assumptions in meaningful units. Use for expert
  quantiles, PreliZ, constrained priors, prior-predictive plausibility and prior
  sensitivity, including power scaling, regularized horseshoe and R2D2 assumptions.
---

# Prior elicitation

A prior is a scientific assumption, not a scale-free default. Work from the
quantity's meaning to a distribution, then check its observable implications.

## Workflow

1. **Define the quantity.** Establish the estimand, population, support, units,
   transformation/link, reference predictor values and information available
   before outcomes. Separate physical bounds from high-probability intervals,
   parameter uncertainty from future-observation variability, and independent
   prior information from outcome-based scaling.
2. **Elicit, do not invent.** Ask for quantiles, probabilities, meaningful predictor
   contrasts and tail judgments; record their source and disagreements. Label
   teaching numbers as illustrative assumptions. Do not tune priors to held-out
   outcomes or fabricate expert answers.
3. **Translate and check.** Use analytic formulas or PreliZ `maxent`/`quartile`.
   Inspect optimizer status and achieved CDFs independently. Maximum entropy is
   conditional on a chosen family and parameterization, not universally
   noninformative. Prefer PreliZ over deprecated `pm.find_constrained_prior`.
4. **Simulate prior predictions.** Run `pm.sample_prior_predictive(draws=..., random_seed=...)`
   inside the reproducible pipeline script; access the resulting DataTree with
   `prior["prior_predictive"]` and persist it into the saved `inference.nc` DataTree
   (`dt["prior_predictive"] = prior["prior_predictive"]`) rather than leaving
   prior checks only in throwaway interactive commands. Check support,
   conditional scales, dataset extremes and scientific contrasts against stated
   plausibility judgments, beyond observed-range coverage. Revisit assumptions
   when predictions are implausible, preserving support and simulation uncertainty.
   These are plausibility checks, not SBC of an inference implementation.
5. **Assess reasonable alternatives.** Vary plausible scales and tails while
   holding data, likelihood, transformations and estimand fixed for a prior
   sensitivity comparison. Rough exploratory fits can flag which assumptions to
   investigate; run reportable sensitivity fits with genuine MCMC (`chains >= 4`,
   preserving `sample_stats`, not ad-hoc quadrature or hand-rolled SciPy samplers)
   and diagnose every posterior supporting reported conclusions with
   divergences, rank R-hat, bulk/tail ESS, estimand-specific MCSE and trace/rank plots.
6. **Report the actual sensitivity.** Compare physical-scale effects, meaningful
   event probabilities, uncertainty intervals and new-observation predictions.
   Stable answers over a few priors do not prove data dominance, global robustness
   or model adequacy. Power sensitivity is local and also needs reliable
   importance weights; its heuristic labels are not scientific decisions.

## Model construction & quick syntax

- **PyMC 6+ named tensors:** Prefer `import pymc.dims as pmd` (`pmd.Data`,
  `pmd.Deterministic`, `pmd.math`) inside `pm.Model(coords=...)`; use
  `.transpose(...).values` / `pmd.as_xtensor(..., dims=...)` at positional
  boundaries. Stay on ordinary `pm.Model` / `dims=` for PyMC 5.x or extension
  limits. Validate row order yourself (dims do not align coordinate labels).
- **Quantile matching & GP lengthscales:** Prefer `preliz.maxent` /
  `preliz.quartile` over deprecated `pm.find_constrained_prior`. For GPs,
  prefer Matérn-5/2 and suppress unresolved short lengthscales (`z ~ Exponential(-log(p_short) * sqrt(ell_lower))`, `ls = z**(-2)` for 1D Matérn PC, or a calibrated inverse-gamma).

## References

Read only the 1–2 reference files directly needed for the task; do not
exhaustively read sibling references:

- [Elicitation, PreliZ, prior predictions and sensitivity](references/elicitation.md)
  — a complete prior-predictive example, unit conversions, expert workflow,
  analytic checks and power reweighting.
- [Shrinkage and regularization](references/shrinkage.md) — regularized horseshoe
  scales, R2D2 variance allocation, geometry and interpretation.
- [GP hyperparameter priors](../pymc-modeling/references/gaussian-processes.md#hyperparameter-priors)
  — lengthscale tail calibration, PC versus inverse-gamma choices, amplitude and
  level confounding, and function-space prior checks when `pymc-modeling` is installed.
- For optional pymc-extras prior factories, serialization, censoring and
  posterior-as-prior transfer, see [extras model tools](../pymc-extras/references/extras-model-tools.md)
  when `pymc-extras` is installed.

Use the installed package's version-matched API documentation when adapting the
examples. PreliZ widgets need an interactive notebook; pymc-extras is optional
and needed only for its R2D2 helper or optional factory workflows. The elicitation
and shrinkage references remain usable without another skill.
