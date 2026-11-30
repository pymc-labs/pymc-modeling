# CausalPy Plugin Guidelines

Use `causalpy-inference` for quasi-experimental Bayesian (and scikit-learn benchmark) causal designs: Difference-in-Differences, Synthetic Control, Interrupted Time Series, Regression Discontinuity, Regression Kink, Instrumental Variables, and Pre-Post/ANECOVA.

## Hard Invariants

1. **Inspect installed library versions** before choosing CausalPy experiment or model classes; check `causalpy`, `pymc`, and `arviz` versions and signatures first.
2. **Test identification assumptions before claiming causal effects:** Audit pre-period fit, parallel trends, donor-pool validity, spillover/SUTVA, and run in-time/in-space placebo or bandwidth sensitivity checks.
3. **Diagnose sampling honestly:** For PyMC-backed experiments, inspect divergences, rank R-hat, bulk/tail ESS, and MCSE (using `arviz-diagnostics` when `pymc-core` is installed) before reporting posterior treatment-effect intervals.
