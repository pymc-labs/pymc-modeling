---
description: Inspect the active Python environment's PyMC ecosystem versions, backends, and compatibility bounds without mutating it.
---

# PyMC Environment & Compatibility Check

Run a read-only inspection of the consuming workspace's Python environment (do **not** install or modify any packages):

1. Report the active Python executable, version, and environment manager (`.venv`, `.pixi`, `conda`, `uv`, system).
2. Query `importlib.metadata.version()` for: `pymc`, `pytensor`, `arviz`, `arviz-stats`, `arviz-plots`, `pymc-extras`, `pymc-marketing`, `bambi`, `causalpy`, `nutpie`, `preliz`, `mlflow`, `h5netcdf`, `zarr`, `numba`, `jax`, `torch`, `mlx`.
3. Summarize the active API era and compatibility constraints:
   - ArviZ `1.x` (`xarray.DataTree`) vs `<1.0` (`InferenceData`).
   - PyMC `6.5+` vs `6.4.x`/`6.3.x` and PyTensor `3.4+` (`cast_policy="numpy+floatX"`) vs `<3.4` (`"custom"`), noting `pymc-extras 0.17.0` and `pymc-marketing 1.3–1.5` pin PyMC `>=6.4.0,<6.5` (`pymc-extras` also caps PyTensor `<3.4`, and `pymc-marketing 1.2.0` pinned PyMC `>=6.3.1,<6.4.0`).
   - Available NUTS samplers (`nutpie`, `pymc`, `numpyro`/`blackjax`).
   - Available trace/DataTree storage backends (`h5netcdf`, `netCDF4`, `zarr`).
4. Flag any version skew or missing optional dependencies relevant to `$ARGUMENTS` without running installer commands unless the user explicitly asks.
