# PyMC Core Plugin Guidelines

Route Bayesian modeling tasks to **one primary skill** first, opening specialist skills only when their domain workflow is actually required:

- General model specification, likelihoods, hierarchies, GPs, time series, sampling, SBC: `pymc-modeling`
- Tabular GLMs, hierarchical & distributional models, response-scale marginal effects (when `bambi` is installed): `bambi-modeling`
- Discrete/Laplace marginalization, state-space/ETS, approximate inference, `Prior`/`ModelBuilder`, specialized distributions: `pymc-extras`
- Specialist—only when needed: advanced `nutpie` backends/adaptation (`nutpie-sampling`), formal prior elicitation/shrinkage/sensitivity (`prior-elicitation`), dedicated diagnostics/LOO/calibration (`arviz-diagnostics`), custom Ops/symbolic graphs (`pytensor-workflows`)

## Hard Invariants

1. **Respect the consuming environment:** Inspect installed versions before writing code; never silently install, upgrade, or downgrade PyMC stack packages.
2. **Use modern APIs when installed:** On PyMC 6+ / ArviZ 1.x, treat inference output as an `xarray.DataTree` (`dt["posterior"]`, `dt["sample_stats"]`) rather than legacy attribute access.
3. **Verify before claiming:** Never report posterior conclusions without checking divergences, rank R-hat, bulk/tail ESS, and estimand-relevant MCSE. Distinguish exploratory runs from reportable inference.
4. **Self-auditing inference archives:** Run prior predictive (`pm.sample_prior_predictive` / `model.prior_predictive`) and posterior predictive (`pm.sample_posterior_predictive` / `model.predict(..., kind="response")`) checks inside the reproducible pipeline script with explicit `random_seed`, save raw inference before costly postprocessing, and persist `prior_predictive` and `posterior_predictive` groups into the saved `inference.nc` DataTree (via `extend_inferencedata=True` or `dt["prior_predictive"] = ...`), not only in throwaway interactive commands.
5. **Genuine MCMC archives:** Fit Bayesian models with genuine PyMC/Bambi MCMC (`pm.sample` / `model.fit` with `nuts_sampler="nutpie"` when installed and compatible, 4+ chains, preserving `sample_stats`) rather than replacing PyMC with ad-hoc quadrature or hand-rolled conjugate SciPy samplers.
6. **Read selectively:** Load only the primary skill for the task and read at most 1–2 directly relevant reference files; do not exhaustively read sibling skills or references.
