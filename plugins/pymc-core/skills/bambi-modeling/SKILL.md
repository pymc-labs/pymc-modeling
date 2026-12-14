---
name: bambi-modeling
description: >-
  Build, inspect, and interpret tabular Bayesian GLMs, hierarchical models,
  distributional regressions (including group-varying scale or shape), and
  response-scale marginal effects or slopes with Bambi (bmb.Model) when
  installed. Use for Wilkinson/formulae syntax, group-specific effects,
  bmb.Prior, custom families, bmb.predict, bmb.interpret (predictions,
  comparisons, slopes), and deciding when to graduate from Bambi to raw PyMC.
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
   distributional models (modeling both mean and scale/shape parameters, e.g.,
   `sigma` for Gaussian/Student-t, `alpha` for Gamma/NegativeBinomial, `kappa`
   for Beta—including group-varying dispersion like `"alpha ~ (1 | group)"`
   when residual spread varies across groups) or standard string formulas
   (`"y ~ x + (1 + x | group)"`). Match `family=` (`"gaussian"`, `"bernoulli"`,
   `"binomial"`, `"poisson"`, `"negativebinomial"`, `"gamma"`, `"beta"`,
   `"categorical"`, `"cumulative"`, `"t"`, etc.) to the outcome support and
   verify default links: `family="gamma"` defaults to
   `link={"mu": "inverse", "alpha": "log"}`, so pass
   `link={"mu": "log", "alpha": "log"}` explicitly when a log-mean link is
   intended to avoid invalid negative means during initialization.
2. **Inspect auto-generated priors and graph.** Build the model (`model.build()`)
   and print `model` / `model.graph()` before fitting. Replace auto-scaled
   defaults with domain-grounded `bmb.Prior(...)` wherever scientific units or
   prior predictive checks demand it.
3. **Check prior predictive plausibility.** Run `prior = model.prior_predictive(draws=..., random_seed=...)`
   inside the reproducible pipeline script, verify outcome support and scales
   before fitting, and persist `prior["prior_predictive"]` into the saved
   `inference.nc` DataTree rather than leaving checks in throwaway commands.
4. **Fit and diagnose.** Run genuine MCMC via `dt = model.fit(draws=..., tune=..., chains=4, random_seed=..., nuts_sampler="nutpie")`
   (when `nutpie` is installed and compatible, preserving `sample_stats` rather than substituting
   ad-hoc quadrature or hand-rolled SciPy samplers; set `noncentered=True` by
   default for weak hierarchies, or test `noncentered=False` under strong group
   data). Access ArviZ 1.x `DataTree` groups via bracket syntax
   (`dt["posterior"]`, `dt["sample_stats"]["diverging"]`) and verify 0 unresolved
   divergences, rank R-hat `< 1.01`, bulk/tail ESS `>= 400`, and estimand MCSE.
   When adding spline (`bs`/`cr`, which are unpenalized fixed-df bases) or other
   flexible nonlinear terms—especially inside nonlinear links or sparse groups—pass
   `idata_kwargs={"log_likelihood": True}` (or call
   `pm.compute_log_likelihood(dt, model=model.backend.model)`) and compare against
   a simpler baseline via `az.loo` before keeping the added complexity. Consult
   `arviz-diagnostics` for convergence failures, LOO/ELPD/Pareto-k, or detailed
   calibration.
5. **Interpret and persist on the response scale.** Run
   `model.predict(dt, kind="response", inplace=True)` inside the pipeline
   script so `posterior_predictive` is saved in `inference.nc`, and use
   `bmb.interpret.plot_predictions`, `bmb.interpret.comparisons`, and
   `bmb.interpret.slopes` (or `model.predict(dt, kind="response_params" | "response")`)
   to communicate effects in natural outcome units rather than raw log-odds or
   log-link coefficients alone.
6. **Know when to graduate to PyMC.** Move to `pymc-modeling` when you need
   custom latent state-space dynamics, ODEs, bespoke non-linear structural
   likelihoods, custom PyTensor Ops, or exact marginalization (`pymc-extras`).

## References

Read the reference only if you need detailed syntax for custom families,
distributional formulas, or `bmb.interpret`:

- [Formulas, priors, predictions, and `bmb.interpret`](references/bambi-workflows.md)
