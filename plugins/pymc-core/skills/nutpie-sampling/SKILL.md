---
name: nutpie-sampling
description: >-
  Configure advanced nutpie Rust NUTS sampling and debug nutpie compilation or
  sampling failures. Use for custom Numba or JAX compilation backends,
  low-rank or gradient-based mass-matrix adaptation, and nutpie-specific
  sample_stats—skip when merely passing `nuts_sampler="nutpie"` in a standard
  `pm.sample` call covered by a primary modeling skill.
---

# nutpie: High-Performance Rust NUTS Sampling for PyMC

Use `nutpie` as the preferred NUTS sampler for continuous PyMC models whenever
it is installed and compatible with the model's PyTensor graph.

## Resolve compatibility first

Inspect installed `nutpie`, `pymc`, `pytensor`, `numba`, and `jax` versions
before configuring backends or adaptation options (`import nutpie; print(nutpie.__version__)`).

## Workflow

1. **Choose the integration route.**
   - Standard PyMC route: `dt = pm.sample(..., nuts_sampler="nutpie", random_seed=..., nuts={...})` (PyMC 6+ prefers `nuts={...}` over deprecated `nuts_sampler_kwargs`)
   - Direct `nutpie` route (gives full control over compilation backend, mass-matrix adaptation, and live progress/debugging):
     ```python
     import nutpie

     compiled = nutpie.compile_pymc_model(model, backend="numba")  # or backend="jax"
     dt = nutpie.sample(compiled, draws=1000, tune=1000, chains=4, seed=42)
     ```
2. **Select the compilation backend deliberately.**
   - `backend="numba"` (default): lowest compilation overhead for small/medium CPU models, runs natively in parallel Rust threads with minimal GIL contention.
   - `backend="jax"`: often faster for large vectorized linear algebra, GPs, or GPU/CPU XLA fusion; higher initial compile cost and requires a JAX-translatable PyTensor graph (check float64 `jax_enable_x64`).
3. **Tune mass-matrix adaptation for hard geometry (only after checking parameterization).**
   - Reparameterize funnels first (non-centering, scaling, identifiability)—better adaptation cannot fix a broken model.
   - When correlated/curved posteriors still mix slowly, explore `nutpie`'s diagonal-plus-low-rank (`low_rank_modified_mass_matrix=True`) or normalizing-flow / gradient-based mass-matrix options (inspect exact kwargs via `inspect.signature(nutpie.sample)`).
4. **Inspect `nutpie` diagnostics honestly.**
   - Check `dt["sample_stats"]` (`diverging`, `energy`, `tree_depth`, `step_size`, `n_steps`, `reached_max_treedepth`) alongside rank R-hat (`< 1.01`), bulk/tail ESS (`>= 400`), and estimand MCSE; consult `arviz-diagnostics` for convergence failures, LOO/ELPD/Pareto-k, or detailed calibration.
   - Note that `nutpie` may emit extra diagnostic variables (e.g., `mean_tree_accept`, `step_size_bar`, `unconstrained_draw` if requested) and supports `store_divergences=True` / `store_gradient=True` for debugging pathological geometry.
5. **Fall back cleanly when unsupported.**
   - Discrete RVs (requiring Metropolis/Gibbs compound steps) or custom Ops without a registered nopython Numba/JAX lowering cannot be sampled natively by `nutpie` (PyTensor's automatic `numba.objmode` fallback wraps `op.perform` under the GIL and is not suitable for multi-threaded Rust `nutpie` sampling). Either marginalize discrete states with `pymc-extras` (`pmx.marginalize`) so `nutpie` can sample the continuous posterior, or use PyMC's sampler (`nuts_sampler="pymc"`). For graphs containing an unlowered Python/SciPy `perform` Op, prefer `compile_kwargs={"mode": Mode(linker="py", optimizer="fast_run")}` (`from pytensor.compile.mode import Mode`, using `cvm` / `backend="c"` only when measured faster with a warm C toolchain; do not force `linker="py"` on pure symbolic graphs) and define the `Op` at module top level for parallel chains (`cores > 1`).

## References

Read the reference only if you need compilation debugging or custom mass-matrix
adaptation options:

- [Backends, mass-matrix adaptation, and troubleshooting](references/nutpie-workflows.md)
