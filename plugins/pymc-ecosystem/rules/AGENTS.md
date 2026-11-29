# PyMC Ecosystem Plugin Guidelines

Route ecosystem modeling tasks to the dedicated skill:

- Formula-based GLMs, hierarchical & distributional models, `bmb.interpret`: `bambi-modeling`
- Quasi-experimental causal designs (DiD, Synthetic Control, ITS, RD, IV, ANCOVA): `causalpy-inference`
- High-performance Rust/Numba/JAX NUTS sampling and mass-matrix adaptation: `nutpie-sampling`

## Hard Invariants

1. **Inspect installed library versions** before choosing APIs; Bambi, CausalPy, and nutpie evolve quickly alongside PyMC and ArviZ.
2. **Diagnose sampling and assumptions:** Always inspect MCMC diagnostics (using `arviz-diagnostics` when `pymc-core` is installed) and, for causal designs, test identification assumptions (parallel trends, placebos, pre-period fit) before reporting treatment effects.
