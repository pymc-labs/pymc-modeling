---
description: Run a structured MCMC, predictive, and LOO diagnostic audit on a saved DataTree (.nc) or current fit.
---

# Diagnose PyMC Inference Output

Follow the `arviz-diagnostics` skill to audit the target inference object (`$ARGUMENTS` if provided, otherwise identify the latest `.nc` DataTree or fit script in the workspace):

1. **Identify provenance:** Report algorithm, chain count, warmup/draw counts, random seed (if recorded), and whether the fit is exploratory or intended for reportable inference.
2. **Computational health (`idata["sample_stats"]` & `idata["posterior"]`):**
   - Count divergences **by chain**; do not hide missing/nonfinite values.
   - Compute rank-normalized split R-hat, bulk ESS, tail ESS, and MCSE for all scientific estimands and key hierarchical/latent scales.
   - Check E-BFMI and inspect trace/rank/energy diagnostics for stuck or drifting chains.
3. **Predictive adequacy:** Inspect posterior predictive checks on task-relevant discrepancies and distinguish in-sample PPCs from held-out validation.
4. **Model comparison (if requested):** Verify pointwise `log_likelihood` exists, inspect PSIS Pareto-k diagnostics before interpreting LOO/ELPD, and report paired SE alongside differences.
5. **Actionable verdict:** Separate computational issues (parameterization, scaling, non-centering) from model misspecification. Recommend root-cause fixes rather than blindly increasing `target_accept` or dropping chains.
