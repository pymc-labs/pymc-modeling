# PyMC Labs Plugin Ecosystem (`pymc-modeling`)

A multi-plugin, multi-harness marketplace of agent **skills**, **lifecycle hooks**, **slash commands**, **specialized subagents**, and **rules** for Bayesian modeling across the PyMC ecosystem—compatible with **Claude Code**, **Antigravity**, and the **Agent Skills CLI (`npx skills add`)**.

Every skill follows the [Agent Skills specification](https://agentskills.io/specification) and includes its own `LICENSE` for standalone distribution.

## Plugins & Skills

Install only the modular plugin(s) you need, or install the complete bundle.

### `pymc-core` (`6.5.0` — PyMC `6.5+`, PyTensor `3.4+`, ArviZ `1.3+` DataTree, `pymc-extras 0.17+`, Bambi, nutpie)

| Skill | Use it for |
|---|---|
| [pymc-modeling](plugins/pymc-core/skills/pymc-modeling/SKILL.md) | Model specification, likelihoods, hierarchies, GPs, time series, mixtures, BART, splines, sampling, predictions, and SBC |
| [pymc-extras](plugins/pymc-core/skills/pymc-extras/SKILL.md) | Exact/Laplace marginalization, Pathfinder/Laplace/DADVI/INLA, state-space & ETS models, specialized distributions, `Prior`/`ModelBuilder`, VIP |
| [bambi-modeling](plugins/pymc-core/skills/bambi-modeling/SKILL.md) | Formula-based GLMs, hierarchical & distributional models, `bmb.Prior`, `bmb.predict`, `bmb.interpret` |
| [nutpie-sampling](plugins/pymc-core/skills/nutpie-sampling/SKILL.md) | Rust-accelerated NUTS sampling (`Numba`/`JAX` backends), low-rank mass-matrix adaptation, divergence debugging |
| [prior-elicitation](plugins/pymc-core/skills/prior-elicitation/SKILL.md) | Expert quantiles, PreliZ (`maxent`/`quartile`), prior predictive checks, power scaling, horseshoe & R2D2 shrinkage |
| [arviz-diagnostics](plugins/pymc-core/skills/arviz-diagnostics/SKILL.md) | DataTree diagnostics (divergences, rank R-hat, bulk/tail ESS, MCSE), PPCs, PSIS-LOO/ELPD, Pareto-k, stacking |
| [pytensor-workflows](plugins/pymc-core/skills/pytensor-workflows/SKILL.md) | Symbolic shapes, broadcasting, numerics, RNG state, compilation/profiling, custom Ops, JAX/PyTorch/MLX lowering |

Includes dual-harness hooks (`env-probe`, `code-guard`, `workflow-guard`), commands (`/pymc-core:diagnose`, `/pymc-core:prior-check`, `/pymc-core:env-check`), and subagents (`model-reviewer`, `diagnostics-auditor`).

### `pymc-marketing` (`1.5.0` — PyMC-Marketing `1.3–1.5`, PyMC `>=6.4.0,<6.5.0`)

| Skill | Use it for |
|---|---|
| [pymc-marketing-mmm](plugins/pymc-marketing/skills/pymc-marketing-mmm/SKILL.md) | Standard & multidimensional MMM, adstock/saturation, lift-test calibration, ROAS/mROAS, `BudgetOptimizer`, native persistence |
| [pymc-marketing-clv](plugins/pymc-marketing/skills/pymc-marketing-clv/SKILL.md) | BTYD (`BG/NBD`, `MBG/NBD`, `Pareto/NBD`, `GammaGamma`), contractual `sBG` retention, `BassModel` diffusion, RFM holdouts |
| [pymc-marketing-choice](plugins/pymc-marketing/skills/pymc-marketing-choice/SKILL.md) | Discrete choice (`MNLogit`, `NestedLogit`, `MixedLogit`, `MaxDiff`, `ConsiderationSet`, Bayesian `BLP`) and `MVITS` product incrementality |
| [pymc-marketing-causal](plugins/pymc-marketing/skills/pymc-marketing-causal/SKILL.md) | Causal DAGs in MMM (`CausalGraphicalModel`), `TBFPC` causal discovery, confounders/mediators/colliders, endogeneity |

Includes marketing-aware hooks, `/pymc-marketing:mmm-audit`, and the `mmm-reviewer` subagent.

### `causalpy` (`1.0.0`)

| Skill | Use it for |
|---|---|
| [causalpy-inference](plugins/causalpy/skills/causalpy-inference/SKILL.md) | Quasi-experimental Bayesian causal inference (DiD, Synthetic Control, ITS, RD/RKD, IV, ANCOVA) and placebo/sensitivity checks |

Includes `/causalpy:causal-check` and the `causal-reviewer` subagent.

### `pymc-mlops` (`1.1.0`)

| Skill | Use it for |
|---|---|
| [pymc-mlflow](plugins/pymc-mlops/skills/pymc-mlflow/SKILL.md) | MLflow experiment tracking, DataTree NetCDF/Zarr artifacts, `pymc_marketing.mlflow` autologging, and native MMM persistence |

## Lifecycle Hooks & Guardrails

`pymc-core` and `pymc-marketing` ship stdlib-only Python lifecycle hooks that automatically adapt to both **Claude Code** (`hooks/hooks.json`, snake_case payloads) and **Antigravity** (root `hooks.json`, camelCase payloads):

1. **`env-probe` (`SessionStart`):** Read-only `importlib.metadata` probe of your workspace's Python environment (never imports PyMC or installs packages). Injects installed versions and API-era notes (e.g., ArviZ 1.x DataTree vs `<1.0`, PyTensor `3.4+` cast policy, `pymc-extras` / `pymc-marketing` PyMC pin skew).
2. **`code-guard` (`PreToolUse` + `PostToolUse` / `PostInvocation`):**
   - Prompts for confirmation before shell commands install or modify PyMC ecosystem packages.
   - Runs fast stdlib AST checks on edited PyMC Python files (`pymc_experimental`, `pm.find_constrained_prior`, missing `random_seed`, undeclared `dims`, `nuts_sampler_kwargs`, `CholeskyCorrTransform(upper=...)`, ArviZ 1.x attribute access, PyMC-Marketing `1.2–1.5` `original_scale` pyfunc & `autolog()` persistence caveats) plus optional `ruff check`.
3. **`workflow-guard` (`PostToolUse` + `Stop`):** Tracks MCMC fit runs and nudges **at most once** before concluding if divergences, rank R-hat, and ESS were not inspected.

### Configuring or Opting Out of Hooks

- `PYMC_HOOK_ENV_PROBE=0` — disable `SessionStart` environment detection.
- `PYMC_HOOK_ALLOW_INSTALL=1` — disable `PreToolUse` package-install prompts.
- `PYMC_WORKFLOW_GUARD_MODE=off` — disable the `Stop` diagnostic nudge.
- In Antigravity, individual hooks can also be disabled via `"enabled": false` in `hooks.json` or plugins toggled via `config.json`.

## Install

### Claude Code (Plugin Marketplace)

From a published checkout (`pymc-labs/pymc-modeling`) or local checkout (`./`):

```text
/plugin marketplace add pymc-labs/pymc-modeling
/plugin install pymc-core@pymc-modeling
/plugin install pymc-marketing@pymc-modeling
/plugin install causalpy@pymc-modeling
/plugin install pymc-mlops@pymc-modeling
```

Convenience and backwards-compatible bundles are also available:

```text
/plugin install pymc-all@pymc-modeling        # All skills across all plugins
/plugin install pymc-modeling@pymc-modeling   # Backwards-compatible core + mlops alias
```

> Use a clean git checkout when installing locally from `./`, as Claude Code copies untracked files (such as `.pixi/`).

### Antigravity

This repository includes `.agents/plugins.json` pointing to `plugins/`, and every plugin under `plugins/<name>/` provides native `plugin.json`, root `hooks.json` (where applicable), `rules/AGENTS.md`, and `skills/`.

To register globally in `~/.gemini/config/plugins.json`:

```json
{
  "entries": [
    { "path": "/path/to/pymc-modeling/plugins" }
  ]
}
```

Or enable/disable individual plugins (`pymc-core`, `pymc-marketing`, `causalpy`, `pymc-mlops`) in Antigravity's plugin settings.

### Agent Skills CLI (`npx skills add`)

Install individual skills into any Agent Skills-compatible client (Cursor, Codex, OpenCode, Claude Code, etc.):

```bash
npx skills add pymc-labs/pymc-modeling
# or from a local checkout:
npx skills add .
```

Choose either a plugin installation or the Skills CLI/manual copy for a given skill—not both—to avoid duplicate skill entries.

## Compatibility & Versioning

- **Marketplace releases** match the target PyMC release (`v6.4.0`, `v6.5.0`, ...).
- **Plugins** carry decoupled versions matched to their primary upstream stack:
  - `pymc-core`: tracks PyMC `6.5.x` (`pytensor 3.4+`, `pymc-extras 0.17.x`, ArviZ `1.3+`, Bambi, nutpie; `pymc-extras 0.17.0` currently pins PyMC `<6.5` and PyTensor `<3.4`).
  - `pymc-marketing`: tracks PyMC-Marketing `1.3–1.5` (which upstream pins to PyMC `>=6.4.0,<6.5.0`; `1.2.x` pinned PyMC `>=6.3.1,<6.4.0`).
  - `causalpy` & `pymc-mlops`: independent SemVer.
- Always use the consuming project's compatible Python environment. Never override dependency pins merely to load a skill or hook.

For new models, prefer `pymc.dims` distributions and named operations when the
installed APIs support the workflow. Preserve
established models and use ordinary PyMC APIs for concrete compatibility
limitations, explaining the reason and any explicit tensor conversions.
Dimension names do not join or reorder coordinate values.

See the [checked stack and dependency bounds](plugins/pymc-core/skills/pymc-extras/references/pymc-extras.md#resolve-compatibility-before-choosing-an-api) for the core/extras environment and [PyMC-Marketing autologging](plugins/pymc-mlops/skills/pymc-mlflow/references/marketing.md) for the MLflow/Marketing stack.

## Benchmarking

This repository includes an isolated outcome benchmark (`benchmark/`, Protocol 5 / `outcomes-v3.1`) that measures whether skill revisions improve real Bayesian modeling quality rather than keyword recall across **8 expert multi-regime task families** spanning all 13 canonical skills and 4 locked worker runtimes (`core` PyMC `6.5`, `extras` `pymc-extras 0.17`, `marketing` PyMC-Marketing `1.5` + MLflow `3.18`, and `causalpy` CausalPy `0.9`). On each seeded task, three fresh agents run under identical model, reasoning effort, tool policy, locked runtime profile, and wall-clock deadline (`1500s` default):

- **`control`**: no PyMC Labs skills.
- **`previous`**: the prior committed skill release.
- **`candidate`**: the new committed skill release.

Each slot runs in a kernel-enforced `bubblewrap` sandbox (`TASK.md`, `inputs/`, and staged skills read-only; writable `output/`; no network routes), and submissions are graded in an isolated assessor subprocess (`python -I`) that never executes participant code on the host. Task prompts enforce **clean controls**: they state only the scientific or engineering goal, neutral input schema, and required output format without pitfall warnings, API workarounds, or diagnostic checklists.

### Five-Pillar Best-Practices Strategy

A passing grade requires both scientific accuracy and general Bayesian modeling best practices, evaluated in a non-dogmatic way that accepts multiple valid parameterizations and implementations:

1. **Genuine probabilistic inference in the target stack**: Verified directly from a persisted `inference.nc` (`posterior` and `sample_stats` consistent with submitted predictions), preventing closed-form or ad-hoc shortcuts while allowing multiple valid model specifications and installed samplers.
2. **Natural-scale prior predictive discipline**: On greenfield modeling tasks, priors are verified via prior predictive simulation from the fitted model so implied pre-data predictions stay plausible in domain units (exempting targeted starter-script or custom-Op debugging tasks).
3. **Computational faithfulness on decision-critical estimands**: Independent MCMC checks on target estimands verify zero divergences, rank-normalized R-hat, bulk and tail effective sample size (ESS), and Monte Carlo standard error (MCSE/SD), without penalizing honest full-model diagnostic audits.
4. **Model criticism and leakage-free validation**: Posterior predictive checks target the domain failure mode (tails, zero mass, autocorrelation, group dispersion, or counterfactual support), validation respects temporal and group boundaries without future leakage, and PSIS-LOO/Pareto-k checks are scoped strictly to exchangeable or grouped-CV problems.
5. **Reproducibility and modern stack hygiene**: Explicit random seeds, self-contained runnable scripts, and valid NetCDF/`DataTree` persistence with bracket indexing on PyMC 6+ / ArviZ 1.x environments (version-gated for older upstream pins such as CausalPy's PyMC 5.x runtime).

### Two-Tier Scoring (Resolving Clean Controls vs. Workflow Discipline)

To enforce best practices without handing `control` a step-by-step checklist in `TASK.md`:

- **Tier A (Hard pass/fail criteria)**: Scientific and decision accuracy on unforgiving held-out problems, independent MCMC convergence verified on `inference.nc`, and unprompted general Bayesian best practices (modern ArviZ 1.x `DataTree` bracket syntax on PyMC 6+, prior predictive check, posterior predictive audit, and explicit seed).
- **Tier B (Unprompted workflow-quality scorecard)**: Non-gating telemetry measured from `inference.nc` and submitted code (`nutpie` and `pymc.dims` adoption, `log_likelihood` storage, ArviZ diagnostic calls, and audit depth), reported alongside Tier A pass rates, quality-weighted speed (`speed_quality`), and paired continuous contrasts (CRPS, calibration, causal error, ROAS error, and decision regret).

See [benchmark/README.md](benchmark/README.md) for the full `outcomes-v3.1` task catalog, locked worker runtimes, offline checks, and live campaign commands. Run local benchmark unit tests (no live agents or tokens) with:

```bash
pixi run --locked -e extras python -m pytest -q tests/test_benchmark_*.py
```

## Maintainer Checks

Shared hook code lives in `shared/pymc_hooks/` and is vendored into each hook-enabled plugin (`plugins/pymc-core/hooks/scripts/` and `plugins/pymc-marketing/hooks/scripts/`) so every plugin directory remains self-contained when copied into plugin caches.

```bash
# Sync vendored hook scripts after editing shared/pymc_hooks/
python3 scripts/sync_plugins.py
python3 scripts/sync_plugins.py --check

# Run manifest, link, frontmatter, and dual-harness hook contract tests
python3 -m unittest tests/test_plugins.py tests/test_hooks.py
# Or with Pixi:
pixi run --locked test-plugins
pixi run --locked check
pixi run --locked check-sync

# Existing PyTensor custom-Op backend matrix (requires Pixi >=0.83.0 on Linux glibc >=2.35)
pixi run --locked test
pixi run --locked -e jax test -m jax
pixi run --locked -e pytorch test -m pytorch
pixi run --locked -e mlx test -m mlx
```

## License

Adapted from [pymc-labs/pymc-modeling](https://github.com/pymc-labs/pymc-modeling).
Licensed under [MIT](LICENSE). Each skill includes the same `LICENSE` file for standalone distribution, including the PyMC Labs copyright notice.
