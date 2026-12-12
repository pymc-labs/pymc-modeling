---
name: bambi-modeling
description: >-
  Build, inspect, and interpret formula-based Bayesian GLMs, hierarchical
  models, and distributional regressions with Bambi (bmb.Model). Use for
  Wilkinson/formulae syntax, group-specific effects, bmb.Prior, custom families,
  bmb.predict, bmb.interpret (predictions, comparisons, slopes), and deciding
  when to graduate from Bambi to raw PyMC.
---

# Bambi: Formula-Based Bayesian Modeling

Use Bambi (`import bambi as bmb`) when a Wilkinson formula cleanly expresses
the regression, hierarchical, spline, or distributional model—retaining full
access to the underlying PyMC model and ArviZ DataTree output.

## Resolve compatibility first

Inspect installed `bambi`, `formulae`, `pymc`, and `arviz` versions before
writing code (`import bambi as bmb; print(bmb.__version__)`). Bambi auto-scales
default weakly informative priors to the data; always inspect generated priors
before fitting.

## Workflow

1. **Specify formula and family.** Write explicit `bmb.Formula(...)` for
   distributional models (modeling both mean and scale/shape parameters) or
   standard string formulas (`"y ~ x + (1 + x | group)"`). Match `family=`
   (`"gaussian"`, `"bernoulli"`, `"binomial"`, `"poisson"`, `"negativebinomial"`,
   `"gamma"`, `"beta"`, `"categorical"`, `"cumulative"`, `"t"`, etc.) to the
   outcome support and link.
2. **Inspect auto-generated priors and graph.** Build the model (`model.build()`)
   and print `model` / `model.graph()` before fitting. Replace auto-scaled
   defaults with domain-grounded `bmb.Prior(...)` wherever scientific units or
   prior predictive checks demand it.
3. **Check prior predictive plausibility.** Run `prior = model.prior_predictive(draws=..., random_seed=...)`
   inside the reproducible pipeline script, verify outcome support and scales
   before fitting, and persist `prior["prior_predictive"]` into the saved
   `idata.nc` DataTree rather than leaving checks in throwaway commands.
4. **Fit and diagnose.** Run genuine MCMC via `idata = model.fit(draws=..., tune=..., chains=4, random_seed=..., nuts_sampler="nutpie")`
   (when `nutpie` is installed, preserving `sample_stats` rather than substituting
   ad-hoc quadrature or hand-rolled SciPy samplers; set `noncentered=True` by
   default for weak hierarchies, or test `noncentered=False` under strong group
   data). Audit divergences, rank R-hat, bulk/tail ESS, and MCSE with
   `arviz-diagnostics`.
5. **Interpret and persist on the response scale.** Run
   `model.predict(idata, kind="response", inplace=True)` inside the pipeline
   script so `posterior_predictive` is saved in `idata.nc`, and use
   `bmb.interpret.plot_predictions`, `bmb.interpret.comparisons`, and
   `bmb.interpret.slopes` (or `model.predict(idata, kind="response_params" | "response")`)
   to communicate effects in natural outcome units rather than raw log-odds or
   log-link coefficients alone.
6. **Know when to graduate to PyMC.** Move to `pymc-modeling` when you need
   custom latent state-space dynamics, ODEs, bespoke non-linear structural
   likelihoods, custom PyTensor Ops, or exact marginalization (`pymc-extras`).

## References

Read the reference only if you need detailed syntax for custom families,
distributional formulas, or `bmb.interpret`:

- [Formulas, priors, predictions, and `bmb.interpret`](references/bambi-workflows.md)
