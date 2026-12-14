---
name: pymc-extras
description: >-
  Model discrete latent variables (exact or Laplace marginalization),
  Bayesian state-space and structural time series (including missing observations
  and ETS), approximate inference (Pathfinder/Laplace/DADVI/INLA), and specialized
  distributions (DiscreteMarkovChain, JointCategorical, extreme values,
  histogram approximation) using pymc-extras extensions for PyMC 6+, plus
  Prior/Censored/Scaled factories, ModelBuilder, VIP reparameterization, and
  prior_from_idata posterior transfer.
---

# PyMC Extras

Use `pymc-extras` (`import pymc_extras as pmx`, never the deprecated
`pymc_experimental` namespace) when it supplies the distribution, elimination
algorithm, state-space implementation, or model-building interface the task
needs. Prefer its maintained algorithms to bespoke Kalman filters, Markov-chain
log densities, or optimizer wrappers; keep ordinary models in core `pymc`.

## Resolve compatibility & quick patterns

Check installed versions and signatures before selecting an API—especially
because downstream packages (such as `pymc-marketing`) may pin an earlier PyMC
or `pymc-extras` minor release. Never override dependency pins or mutate a
working environment merely to load this skill.

- **Exact discrete / Laplace marginalization:** `marginal_model = pmx.marginalize(model, [discrete_rv])` (or `laplace_approx={rv: Q}` for approximate Gaussian integration) lets continuous samplers like `nuts_sampler="nutpie"` sample the continuous posterior; recover marginalized latent states via `pmx.marginal.recover(...)` before interpreting them or making same-unit predictions.

## Choose the focused reference

Read only the 1–2 reference files directly needed for the task; do not
exhaustively read sibling references or `references/pymc-extras.md` unless you
need compatibility bounds or routing help:

| When working on | Reference |
|---|---|
| Compatibility bounds, feature routing, validation rules, experimental MLX MCLMC | [Feature selection and compatibility](references/pymc-extras.md) |
| `DiscreteMarkovChain`, `JointCategorical`, count/difference/extreme-value distributions, `histogram_approximation` | [Extras distributions](references/extras-distributions.md) |
| Linear-Gaussian state-space models, structural components, ETS innovations, forecasting | [Extras state-space workflows](references/extras-statespace.md) |
| `Prior`, `Censored`, `Scaled`, `as_model`, `ModelBuilder`, VIP reparameterization, `prior_from_idata` | [Extras model tools](references/extras-model-tools.md) |
| Exact discrete/conjugate and Laplace marginalization & conditional recovery | [Mixtures and marginalization](../pymc-modeling/references/mixtures.md) |
| `pmx.fit` (`laplace`, `pathfinder`, `dadvi`, `INLA`) and `pmx.find_MAP` | [Approximate inference](../pymc-modeling/references/approximate-inference.md) |
| `R2D2M2CP` shrinkage priors | [Shrinkage](../prior-elicitation/references/shrinkage.md) |
| B-spline basis utilities (`pymc_extras.utils.spline`) | [Splines and distributional regression](../pymc-modeling/references/splines-distributional.md) |

## Validation contract

1. Verify support, event/batch shapes, finite initial log density, and predictive
   draws; a clean import or finite objective is not validation.
2. Check small cases against an independent oracle (finite enumeration, conjugate
   moments, SciPy densities, or a standalone Kalman recursion).
3. Clearly distinguish exact operations (discrete/conjugate elimination) from
   approximations (Laplace, Pathfinder, DADVI, `histogram_approximation`,
   `prior_from_idata`).
4. Recover marginalized latent variables before interpreting them or making
   same-unit predictions.
5. Access ArviZ 1.x `DataTree` groups via bracket indexing (`dt["posterior"]`,
   `dt["sample_stats"]["diverging"]`) and verify 0 unresolved divergences, rank
   R-hat `< 1.01`, bulk/tail ESS `>= 400`, and estimand MCSE on every posterior
   supporting reportable inference; consult `arviz-diagnostics` for convergence
   failures, LOO/ELPD/Pareto-k, or detailed calibration.
