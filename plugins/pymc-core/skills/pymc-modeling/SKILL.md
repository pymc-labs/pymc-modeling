---
name: pymc-modeling
description: >-
  Build, revise, and debug Bayesian models with PyMC. Use when choosing
  likelihoods and priors, specifying model/data dimensions, fitting hierarchical
  models, GPs, time series, mixtures, BART or splines, selecting inference
  methods, resolving failed initial evaluation or model/data shape errors,
  generating predictions, or testing model code with simulated data and
  simulation-based calibration (SBC). Covers PyMC 6+, PyTensor 3+ and ArviZ
  1.0 DataTree workflows. For pymc-extras extensions, use pymc-extras.
---

# PyMC modeling

Choose a useful starting point: a simple scaffold, an established subject-matter
model, or a decomposition of a larger target model. Expand, simplify or branch
as the question, data and checks warrant. Use the consuming project's data and
Python environment; check installed APIs and package compatibility (targeting
PyMC 6+, PyTensor 3+, and ArviZ 1.x `DataTree` when installed).

## Choose the primary task

Load only the primary skill needed; add a specialist skill only when the task
genuinely requires its domain workflow:

- Construct, fit or initialize a model: `pymc-modeling`.
- Formula-expressible GLMs, hierarchical/distributional regressions, and response-scale marginal effects (when `bambi` is installed): `bambi-modeling`.
- `pymc-extras` distributions, marginalization, state-space models or factories: `pymc-extras`.
- Elicit prior assumptions, PreliZ or shrinkage priors: `prior-elicitation`.
- Diagnose an existing completed fit or run LOO/PPC audits: `arviz-diagnostics`.
- Symbolic shapes, gradients, compilation or custom Ops: `pytensor-workflows`.
- MLflow tracking or logged MMM restoration: `pymc-mlflow`.

## Choose the tensor interface

Prefer `import pymc.dims as pmd` distributions, `pmd.Data`, `pmd.Deterministic`,
and named `pmd.math` operations for new models on PyMC `>= 6.0` when installed
versions support the workflow (`with pm.Model(coords=...) as model:` still wraps
the model; validate finite unmasked arrays before `pmd.Data`, and use
`.transpose(...).values` / `pmd.as_xtensor(..., dims=...)` at positional-tensor
boundaries).

On PyMC 5.x environments (such as `causalpy` stacks pinned below PyMC 6.0), use
ordinary `pm.Model` and `dims=` APIs rather than `pymc.dims`. Also use ordinary
PyMC APIs for concrete compatibility limitations or established models; state
the reason and make axis order explicit. Do not rewrite an existing fitted model
merely to change interfaces. Neither ordinary `dims=` nor named computation
joins or reorders coordinate values.

## Workflow

1. **Formulate.** State the estimand or prediction target, observation units,
   outcome support, grouping/time structure, selection and missingness, and what
   information is available at prediction time. Separate predictive, inferential
   and causal claims; respect data authorization and retain source identities.
2. **Specify and inspect.** Match the likelihood to the observation process;
   choose identifiable parameterizations and priors in declared units. Check
   row alignment, shapes, support and finite initial log density. Ordinary `dims`
   label positional tensors; they do not join coordinates.
   Use known-parameter simulated cases to probe new implementations and their
   failure modes; use scoped SBC when repeated inference checks are warranted.
3. **Check prior predictions.** Simulate before fitting (`pm.sample_prior_predictive`) inside the reproducible pipeline script and compare support, scales and decision-relevant features to domain knowledge; retain `prior_predictive` in the saved archive. Do not tune priors solely to the realized extrema.
4. **Explore, then fit for inference.** Prefer nutpie when compatible and installed.
   Short preliminary fits can reveal bugs, difficult geometry or gross misfit;
   label them exploratory, not reliable posterior inference. For reportable
   results, allocate warmup and draws from adaptation and required ESS/MCSE.
   Save results before diagnostics or plotting.
5. **Diagnose, then criticize.** Inspect divergences, rank R-hat, bulk/tail ESS,
   MCSE and chain/rank plots. Diagnose every divergence. Unreliable computation
   leaves posterior conclusions unresolved; it does not disprove a likelihood.
   Use posterior predictive discrepancies to check the observation model.
   In-sample PPCs are not held-out validation.
6. **Predict, decide and revise.** Preserve training identities and align new
   inputs; distinguish latent means from noisy observations. For recommendations,
   propagate uncertainty through stated consequences, utilities and constraints,
   or hand off the inference without inventing the decision maker's values.
   Retain relevant model variants and explain how changed assumptions affect
   estimands, predictions and decisions—not just which has the best score.
   Adaptive PPC/CV-driven search can overfit; do not present its winner as uniquely
   confirmed or change seeds/criteria merely to obtain a favorable result.

## Quick-reference defaults

- **Self-auditing MCMC archives (`inference.nc`):** Run genuine MCMC (`pm.sample(..., chains=4, nuts_sampler="nutpie", random_seed=...)` when `nutpie` is installed and compatible, preserving `sample_stats`) rather than replacing PyMC with ad-hoc quadrature or hand-rolled conjugate SciPy samplers. Run `pm.sample_prior_predictive` and `pm.sample_posterior_predictive(..., extend_inferencedata=True)` inside the reproducible pipeline script and persist `prior_predictive` and `posterior_predictive` groups (e.g., `dt["prior_predictive"] = prior["prior_predictive"]`) into the saved `inference.nc` DataTree rather than leaving checks only in throwaway interactive commands.
- **Sampling & ArviZ 1.x DataTree:** Prefer `pm.sample(..., nuts_sampler="nutpie", random_seed=...)` when `nutpie` is installed and compatible; save raw inference (`dt.to_netcdf(...)`) before postprocessing. PyMC 6 returns `xarray.DataTree`: use bracket indexing `dt["posterior"]` / `dt["sample_stats"]` (not attribute access). Call `pm.compute_log_likelihood(dt, model=model)` explicitly before `az.loo(dt)` (ArviZ 1.x removes WAIC; state interval probability and type, default 89% ETI). Similar stacking weights do not imply model equivalence.
- **GP lengthscale priors:** Start smooth nonperiodic GPs with **Matérn-5/2** (not `ExpQuad` unless infinite smoothness is justified). Suppress unresolved short lengthscales (`z ~ Exponential(-log(p_short) * sqrt(ell_lower))`, `ls = z**(-2)` for 1D Matérn PC, or a calibrated inverse-gamma), regularize amplitude and noise in natural units, and avoid duplicating a flat long-scale GP with a redundant intercept.
- **Discrete latents:** Marginalize supported finite discrete RVs with `pmx.marginalize(model, [...])` (from `pymc_extras`) so `nutpie` can sample the continuous posterior, then recover marginals before interpreting latent states.

Sampler preferences, warmup starting points and interval defaults are implementation
conventions, not universal Bayesian workflow requirements. Choose them for the task.

## Read only what the task needs

Read only the 1–2 reference files directly needed for the task; do not
exhaustively read sibling references or other skills unless the task genuinely
requires them.

| When working on | Reference |
|---|---|
| End-to-end fitting, diagnostics and scientific checks | [Workflow](references/workflow.md) |
| Model construction, data containers and dimensions | [Model and data](references/model-data-dimensions.md) |
| Failed initialization, shape errors, stuck sampling or warnings | [Troubleshooting](references/troubleshooting.md) |
| Group effects, pooling and parameterization | [Hierarchical models](references/hierarchical.md) |
| Outcome support, censoring, multivariate families and Jacobians | [Likelihoods](references/likelihoods.md) |
| Algorithms, backends, budgets and persistence | [Sampling](references/sampling.md) |
| pymc-extras extensions (marginalization, state-space, distributions, tools) | [PyMC Extras skill](../pymc-extras/SKILL.md) |
| Variational, Laplace and Pathfinder approximations | [Approximate inference](references/approximate-inference.md) |
| GP hyperpriors, covariance models and finite-basis error | [Gaussian processes](references/gaussian-processes.md) |
| Temporal dependence, differential equations and forecasting | [Time series](references/time-series.md) |
| Label invariance and discrete elimination | [Mixtures](references/mixtures.md) |
| External densities, simulators and predictive callbacks | [Custom likelihoods](references/custom-likelihoods.md) |
| Conditioning, interventions and graph transformations | [Transformations](references/transformations.md) |
| In-sample criticism and new-input prediction | [Predictive checks](references/predictive-checks.md) |
| Tree ensembles and prediction state | [BART](references/bart.md) |
| Basis penalties and distributional predictors | [Splines](references/splines-distributional.md) |
| Formula-based hierarchical/distributional GLMs and `bmb.interpret` (when `bambi` is installed) | [Bambi modeling skill](../bambi-modeling/SKILL.md) |
| Simulated-data experiments, SBC, numerical oracles and mocks | [Model testing](references/model-testing.md) |
| Advanced numerical and extension interfaces | [Interface boundaries](references/interface-boundaries.md) |

For version-specific APIs, use `help()` or `inspect.signature()` on the installed
object in the consuming environment, then consult version-matched official
documentation or source.
