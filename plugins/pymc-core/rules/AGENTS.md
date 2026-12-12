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
4. **Reproducibility:** Pass an explicit `random_seed` to sampling and predictive calls and save raw inference data before costly postprocessing.
5. **Read selectively:** Load only the primary skill for the task and read at most 1–2 directly relevant reference files; do not exhaustively read sibling skills or references.
