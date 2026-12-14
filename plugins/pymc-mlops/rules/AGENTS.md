# PyMC MLOps Plugin Guidelines

Use `pymc-mlflow` for MLflow experiment tracking, DataTree NetCDF/Zarr artifact persistence, `pymc_marketing.mlflow` autologging, and MMM/CLV model restoration.

## Hard Invariants

1. **Persist self-auditing MCMC archives explicitly:** Generic `pymc_marketing.mlflow.autolog()` does not persist its upstream MLflow root artifact `idata.nc` / `idata.zarr`; serialize (e.g., local `inference.nc`) and log a genuine MCMC `DataTree` (4+ chains, preserving `sample_stats`, accessed via bracket syntax `dt["..."]` / `mmm.idata["..."]`, never ad-hoc quadrature or hand-rolled SciPy substitutes) before postprocessing, and persist `prior_predictive` and `posterior_predictive` groups generated inside the reproducible pipeline script.
2. **Separate tracking from deployment:** Logging artifacts or registering a wrapper is not equivalent to serving or validating a production endpoint.
3. **Respect upstream limitations:** On PyMC-Marketing 1.2.0–1.5.0, prefer native `MMM.load` restoration over the built-in `pyfunc` route when `original_scale` forwarding fails.
