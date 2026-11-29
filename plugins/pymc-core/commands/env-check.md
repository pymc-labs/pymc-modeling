---
description: Inspect the active Python environment's PyMC ecosystem versions, backends, and compatibility bounds without mutating it.
---

# PyMC Environment & Compatibility Check

Run a read-only inspection of the consuming workspace's Python environment (do **not** install or modify any packages):

1. Report the active Python executable, version, and environment manager (`.venv`, `.pixi`, `conda`, `uv`, system).
2. Query `importlib.metadata.version()` for: `pymc`, `pytensor`, `arviz`, `arviz-stats`, `arviz-plots`, `pymc-extras`, `pymc-marketing`, `bambi`, `causalpy`, `nutpie`, `preliz`, `mlflow`, `h5netcdf`, `numba`, `jax`, `torch`, `mlx`.
3. Summarize the active API era and compatibility constraints:
   - ArviZ `1.x` (`xarray.DataTree`) vs `<1.0` (`InferenceData`).
   - PyMC `6.4+` vs `6.3.x` (noting `pymc-marketing 1.2.0` pins PyMC `>=6.3.1,<6.4.0`).
   - Available NUTS samplers (`nutpie`, `pymc`, `numpyro`/`blackjax`).
   - Available NetCDF engines (`h5netcdf`, `netCDF4`, `scipy`).
4. Flag any version skew or missing optional dependencies relevant to `$ARGUMENTS` without running installer commands unless the user explicitly asks.
