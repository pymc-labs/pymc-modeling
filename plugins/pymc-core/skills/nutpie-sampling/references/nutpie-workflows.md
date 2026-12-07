# nutpie Backends, Adaptation, and Troubleshooting

## Inspect Installed Capabilities

`nutpie` evolves rapidly; always verify exact signatures in the active
environment:

```python
import inspect
import nutpie

print("nutpie:", nutpie.__version__)
print("compile_pymc_model:", inspect.signature(nutpie.compile_pymc_model))
print("sample:", inspect.signature(nutpie.sample))
```

## Numba vs JAX Backend Tradeoffs

| Dimension | `backend="numba"` | `backend="jax"` |
|---|---|---|
| Compile time | Fast for small/medium graphs | Slower initial XLA trace/compile |
| Runtime throughput | Strong on scalar/small-tensor CPU graphs | Strong on large matrix ops, GPs, batched likelihoods, accelerators |
| Graph compatibility | Supports most PyTensor CPU Ops + custom Numba overloads | Requires JAX-lowerable Ops (`pytensor-workflows` custom-backends) |
| Float precision | Native `float64` | Ensure `float64` is enabled if high-precision logp/gradients are needed |
| Threading / BLAS | Avoid BLAS oversubscription (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) when running many chains in parallel | XLA manages threading; tune `cores` / chain batching carefully |

## Advanced Adaptation & Debugging Flags

Inspect availability in the installed version before passing these kwargs to
`nutpie.sample`:

- **`low_rank_modified_mass_matrix=True`:** Uses Fisher/gradient-informed low-rank updates on top of the diagonal mass matrix; often dramatically improves ESS/second on correlated posteriors (e.g., regression collinearity, GP hyperparameters, MMM adstock/saturation coupling).
- **`store_divergences=True` / `store_unconstrained=True` / `store_gradient=True`:** Captures unconstrained parameter locations and gradients at divergent transitions—invaluable for locating where Neal's funnel or boundary blow-ups occur (`az.plot_pair` highlighting divergences).
- **`max_treedepth` / `target_accept`:** Increase only as a diagnostic probe or after verifying parameterization; hitting `max_treedepth` persistently usually signals strong posterior curvature, unscaled predictors, or improper tails.
- **Initialization (`init_mean`, `jitter_rvs`, `use_grad_based_mass_matrix`):** When initial energy is non-finite (`-inf` or `NaN`), first debug `model.point_logps()` and `model.debug()` in PyMC (`pymc-modeling` troubleshooting) rather than masking bad support with narrow jitter.

## Common Failure Modes

1. **Discrete variables present in model:** `nutpie` samples purely continuous unconstrained spaces. Fix by marginalizing discrete latents with `pymc-extras` (`pmx.marginalize`) or falling back to `pm.sample(nuts_sampler="pymc")`.
2. **Unsupported PyTensor Op in Numba/JAX:** Read the exact Op name in the traceback; either rewrite using standard PyTensor primitives (`pytensor-workflows`), switch between `numba` and `jax`, or register a backend overload.
3. **Slow wall-clock time despite high CPU load:** Check for BLAS thread contention (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) when running `chains >= 4`.
4. **Silent `pm.sample(..., nuts_sampler="nutpie")` seed keyword mismatch:** `pm.sample` takes `random_seed=...`, whereas direct `nutpie.sample` takes `seed=...`. Always pass an explicit seed and verify reproducibility.
