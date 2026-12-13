# PyMC-Marketing Plugin Guidelines

Route Bayesian marketing analytics tasks to the matching domain skill:

- Media Mix Modeling (standard & multidimensional MMM), adstock/saturation, lift tests, `BudgetOptimizer`: `pymc-marketing-mmm`
- Buy-Till-You-Die CLV (`BG/NBD`, `MBG/NBD`, `Pareto/NBD`, `GammaGamma`, `sBG`) and `BassModel` diffusion: `pymc-marketing-clv`
- Discrete choice (`MNLogit`, `NestedLogit`, `MixedLogit`, `MaxDiff`, `BLP`) and `MVITS` product incrementality: `pymc-marketing-choice`
- Marketing causal DAGs, `TBFPC` causal discovery, confounders/mediators/colliders, endogeneity: `pymc-marketing-causal`

## Hard Invariants

1. **Check version pins first:** PyMC-Marketing `1.3–1.5` requires PyMC `>=6.4.0,<6.5.0`, `pymc-extras >=0.16.0,<0.17.0`, and ArviZ `>=1.2,<2.0` (`1.2.0` pinned PyMC `>=6.3.1,<6.4.0`). Inspect installed versions and signatures before generating code; never override environment pins without user confirmation.
2. **Validate domain assumptions:** Check prior predictive ROAS/saturation scales, convergence diagnostics, and business constraints before recommending budget shifts or CLV forecasts.
3. **Separate observational fit from causal claims:** State DAG assumptions explicitly and calibrate MMM attribution with lift tests/experiments whenever available.
4. **Self-auditing MCMC archives:** Run genuine PyMC MCMC (`model.fit` / `pm.sample` with `nuts_sampler="nutpie"` when installed and compatible, 4+ chains, explicit `random_seed`, preserving `sample_stats`) plus prior and posterior predictive checks inside the reproducible pipeline script, persisting `prior_predictive` and `posterior_predictive` groups into `inference.nc` rather than leaving checks in throwaway commands or substituting ad-hoc quadrature/SciPy samplers.
5. **Read selectively:** Load only the primary skill for the task and read at most 1–2 directly relevant reference files; consult cross-skills only when explicitly needed.
