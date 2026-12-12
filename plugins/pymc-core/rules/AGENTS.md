# PyMC Core Plugin Guidelines

Route Bayesian modeling tasks to the most specific skill in this plugin:

- Model specification, likelihoods, hierarchies, GPs, time series, sampling, SBC: `pymc-modeling`
- Marginalization, Pathfinder/Laplace/DADVI/INLA, state-space/ETS, `Prior`/`ModelBuilder`, specialized distributions: `pymc-extras`
- Formula-based GLMs, hierarchical & distributional models, `bmb.interpret`: `bambi-modeling`
- High-performance Rust/Numba/JAX NUTS sampling and mass-matrix adaptation: `nutpie-sampling`
- Expert quantiles, PreliZ, prior predictive checks, prior sensitivity, shrinkage: `prior-elicitation`
- Posterior diagnostics (divergences, rank R-hat, ESS, MCSE), PPCs, LOO/ELPD, stacking: `arviz-diagnostics`
- Symbolic tensors, broadcasting, gradients, compilation, custom Ops & backends: `pytensor-workflows`

## Hard Invariants

1. **Respect the consuming environment:** Inspect installed versions before writing code; never silently install, upgrade, or downgrade PyMC stack packages.
2. **Use modern APIs when installed:** On PyMC 6+ / ArviZ 1.x, treat inference output as an `xarray.DataTree` (`idata["posterior"]`, `idata["sample_stats"]`) rather than legacy attribute access.
3. **Verify before claiming:** Never report posterior conclusions without checking divergences, rank R-hat, bulk/tail ESS, and estimand-relevant MCSE. Distinguish exploratory runs from reportable inference.
4. **Self-auditing inference archives:** Run prior predictive (`pm.sample_prior_predictive` / `model.prior_predictive`) and posterior predictive (`pm.sample_posterior_predictive` / `model.predict(..., kind="response")`) checks inside the reproducible pipeline script with explicit `random_seed`, save raw inference before costly postprocessing, and persist `prior_predictive` and `posterior_predictive` groups into the saved `idata.nc` DataTree (via `extend_inferencedata=True` or `idata["prior_predictive"] = ...`), not only in throwaway interactive commands.
5. **Genuine MCMC archives:** Fit Bayesian models with genuine PyMC/Bambi MCMC (`pm.sample` / `model.fit` with `nuts_sampler="nutpie"`, 4+ chains, preserving `sample_stats`) rather than replacing PyMC with ad-hoc quadrature or hand-rolled conjugate SciPy samplers.
6. **Read selectively:** Load only the primary skill for the task and read at most 1–2 directly relevant reference files; do not exhaustively read sibling skills or references.
