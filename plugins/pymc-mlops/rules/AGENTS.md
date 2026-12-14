# PyMC MLOps Plugin Guidelines

Use `pymc-mlflow` for MLflow experiment tracking, DataTree NetCDF/Zarr artifact persistence, `pymc_marketing.mlflow` autologging, and MMM/CLV model restoration.

## Hard Invariants

1. **Persist raw inference data explicitly:** Generic `pymc_marketing.mlflow.autolog()` does not persist `idata.nc` / `idata.zarr`; always serialize and log the raw DataTree artifact before postprocessing.
2. **Separate tracking from deployment:** Logging artifacts or registering a wrapper is not equivalent to serving or validating a production endpoint.
3. **Respect upstream limitations:** On PyMC-Marketing 1.2.0–1.5.0, prefer native `MMM.load` restoration over the built-in `pyfunc` route when `original_scale` forwarding fails.
