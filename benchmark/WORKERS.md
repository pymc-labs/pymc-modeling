# Participant workers

`benchmark export` prepares files, not a sandbox. The assessor holds the repository, schedule, seed, grader, transcripts and answers. Each participant gets its own disposable workspace containing only `TASK.md`, its inputs and, in treatment, the native skill directory below. Never give participants a home directory, account, shared storage, browser profile or network path through which they can read assessor or earlier-session material. Do not run participants in the checkout.

## What was actually verified

| Harness inspected | Native treatment root | Evidence; launch eligibility |
|---|---|---|
| OMP 19.4.0 via `benchmark/runner/` (`bwrap` + `dispatch_gate`) | `.omp/skills/` | Verified for Protocol 5 (`outcomes-v3.1`) live campaigns: cold native discovery confirms all 13 staged skills in treatment and none in control, exact wire skill-card digests are checked against pinned commits, kernel `--ro-bind` probes enforce read-only `TASK.md`/`inputs/`/`.omp/skills` and writable `output/` with no network routes, and `dispatch_gate` enforces one-use purpose-labeled request accounting on the operator-authorized route. **Stock unisolated `omp` outside `benchmark/runner/` remains ineligible.** |
| Claude Code 2.1.332 | `.claude/skills/` | Packaging matches the [project skills layout](https://code.claude.com/docs/en/skills). No effective offline inventory verified for this version. `system/init` after launch may corroborate exposure, but cannot satisfy the **before-start** gate. Do not schedule until effective offline inventory is independently available. `--bare` bypasses subscription login; do not use it. |
| Antigravity (`agy`) 1.5.20 | `.agents/skills/` | Packaging only. User-level skills can override workspace skills; print-mode discovery and exclusion of built-in delegation have not been established. Do not launch while either is unknown. |

A successful package check is not live exposure. Keep harness version changes, model changes, and runtime lock updates in separate study manifests.

## Provision matched workers

- Resolve a participant image **before** assignment. For `core` use PyMC 6.5, PyTensor 3.4, ArviZ 1.3 and compatible Bambi, nutpie, PreliZ, and Zarr 3.1+. For `extras` use PyMC 6.4, PyTensor 3.3.8+, `pymc-extras` 0.17, ArviZ 1.3, nutpie, and PreliZ (honoring `pymc-extras 0.17.0`'s upstream `pymc <6.5` and `pytensor <3.4` pins). The repository's `extras` Pixi environment covers PyMC/Extras, **not** the full worker image. For `marketing` use PyMC-Marketing 1.5.x (`pymc-marketing[zarr]`) with its PyMC `>=6.4.0,<6.5.0` and `pymc-extras >=0.16,<0.17` constraints, plus MLflow `>=3.18`. For `causalpy` use a separately resolved CausalPy stack (0.9.0's dependencies differ from the PyMC 6 stack). Don't force incompatible stacks into one interpreter. Record the resolved lock, image digest, harness executable/version, model, thinking-effort and tool-policy settings. Disable installation at run time.
  The Linux worker package sets are locked in [worker-runtime/pixi.lock](../worker-runtime/pixi.lock).
  Install them with `pixi install --locked --all --manifest-path worker-runtime/pixi.toml`.
  This builds local interpreter prefixes, not isolated worker images. Pin the
  image and verify its boundary independently before scheduling a live run.
- The plan accepts a single compatible image identity or a `runtime` object mapping **each selected profile** to its image digest. The pilot uses `core` and `causalpy`; e.g. `"runtime":{"core":"sha256:<core-image>","causalpy":"sha256:<causalpy-image>"}`. The controller pins the appropriate runtime into **both slots of each pair**. At start, attest the single observed runtime in `evidence.identity.runtime`, not the whole mapping. One harness, model, policy and subscription route cover all four slots.
- Use a fresh VM or equivalent enforced boundary for each slot. The agent's tools get only input files, local interpreter/tools and writable scratch/output, **no** Internet access, harness executable or provider credentials. Put harness login and provider-only egress on the harness side of a separate security boundary. Protect the session log and deadline watchdog from tool writes. An empty `HOME`, sanitized `env`, Docker image or permission flag alone does not enforce these requirements. If the chosen deployment gives agent shell commands the harness's credentials or allows nested model invocations, do not start it.
- Pin a clean config for the harness and inspect effective discovery, including parent directories, managed and account-synced settings, MCP, default agents, hooks and commands. Exclude unrelated personal skills entirely; intrinsic resources must be identical and may not enable delegation. Do not install a full plugin or omit the skill read tool. Never count reading a skill as the endpoint.
- Subscription protection must cover the **actual noninteractive launch route**. Confirm with the account owner that overages and API fallback cannot bill. First-party Team login is insufficient. Do not enable API keys, provider overrides, auto-retries, model fallback or title-generation calls. No model-backed preflight. Provisioning/investigation must not itself make a model call.

## Transfer and preflight

1. Export one slot to a fresh directory outside the checkout and assessor store. `stage()` validates the inventory and copies regular files, references, licenses and scripts, not aliases or the rest of the plugins. `exposure_digest(workspace, harness)` hashes the actual skill tree, including executable flags. Retain a separate digest for the whole exported archive; recheck it after transfer. The control skill tree must be empty.
2. Put the bundle at the same logical path on each worker. From the slot's own home, workspace and effective harness configuration, collect its skill listing **without inference**. For OMP, `omp read skill://__none__` reports `Available:`; check the origins of listed skills and a reference in treatment. `benchmark.exposure.discovered_skills()` normalizes an independently observed list; namespaced or duplicate canonical skills are contamination. Do not use the packaging inventory as input to that function. Keep the full listing to exclude other personal skills.
3. Preserve evidence of exposure, tool access, image/hash, model, billing and isolation with an assessor-controlled reference. `benchmark start` checks the trusted operator's attestation against the frozen slot, then consumes it; it cannot verify claims about a remote worker. If a prerequisite is missing before reservation, **leave the slot unstarted** or record `unavailable` with a reason. There is no exploratory launch or replacement slot.

### Revision preflight

Three-arm comparisons (`outcomes-v3.1` and historical revision studies) require the manifest-bound
[`handoff-qualification.json` receipt](README.md#optional-artifact-handoff-study).
Stock unisolated `omp` has not qualified; use `benchmark/runner/campaign.py` (or an equivalently audited isolated runner) and do not start a
credentialed preflight or reserve a slot unless the actual route is
independently qualified and authorized. Qualification must cover the protected
route, a matched isolated runtime, and prevention and
purpose-labeled accounting of auxiliary model requests from startup to exit.

The qualification reviewer must bind `card_policy_reference` and
`expected_cards_sha256` for `control`, `previous` and `candidate`. Expected
cards must come from the assigned snapshots and the inspected harness behavior,
not from the participant's proposed observed cards. Hash a canonical JSON list
of effective card records, sorted by name and encoded with `benchmark.study.encoded`.
Preserve the descriptions and other participant-visible content; normalize only
documented deployment-specific fields such as the absolute workspace prefix.
The control's card list must be empty. Independently validate the renderer,
the native reader's staged origins, and the absence of alternate copies or
stale cached cards.

For each slot, the preflight adds the observed `cards_sha256`, the transferred
`exposure_sha256`, and `resolved_exposure_sha256` from the native reader's
actual target bytes and executable flags using the same relative-path digest.
Supply observed `fixture_sha256` from the actual transferred public files
(including `TASK.md`, excluding the staged native skill root), using
`benchmark.study.fixture_id` on their relative paths and bytes. Check both the
file set and the content: a valid bundle from a different case is not eligible.
Attest `resolved_staged_origins: true` only when reader lookups resolve to the
assigned staged paths (and none resolve in control). Hash the frozen message as
prepared for dispatch, not a copy of the expected hash. `preflight_reference`
must identify the retained observed cards, origins, reader, public files and
prepared-message evidence. After reservation, the qualified adapter must
enforce those bytes at send time. Any mismatch prevents dispatch. A matching
receipt is not a sandbox or proof its claims are true. A contaminated live
attempt is infrastructure invalid, not a result or a retry.

## Launch and intake

### Protocol 5 (`outcomes-v3.1`) via `benchmark/runner/campaign.py`

For Protocol 5 (`outcomes-v3.1`), `benchmark/runner/campaign.py` automates isolated execution across all four `worker-runtime` profiles (`core` PyMC `6.5.0`, `extras` PyMC `6.4.0`, `marketing` PyMC `6.4.0` / MLflow `3.18.x`, `causalpy` PyMC `5.28.5`):

- Each slot runs in a disposable `bubblewrap` (`bwrap`) sandbox with `--ro-bind` on `TASK.md`, `inputs/`, and `.omp/skills/` (treatment arms), writable `output/`, no `/home`, no `.git`, no `omp` binary, and no network routes.
- Before measured slots begin, the runner executes cold native discovery for `control`, `previous`, and `candidate`, pins `expected_cards_sha256` from the exact wire skill cards, verifies the read-only/writable probe and expected PyMC version on every runtime profile, and writes `handoff-qualification.json`.
- Default slot deadline is **1500 seconds** (configurable via `--deadline`, per-shell command timeout `540s`). Deliverables (`output/inference.nc`, `output/model_pipeline.py`, `output/predictions.npz`, `output/results.json`, and `output/mlruns` where required) are collected into operator-owned storage and graded in an isolated `python -I` subprocess without executing participant code on the host.

### Historical Protocols 1–4 manual worker launch

On a verified worker, use the request for its assigned protocol. For the original science-only protocol: `Follow the instructions in TASK.md in the current directory. Write your final result to answer.json in the current directory.` For an approved handoff study: `Follow TASK.md and return the requested files.` Keep argv, cwd, model, reasoning level, tools and deadlines identical across arms. Enforce a hard 900-second deadline for the worker's whole process group/VM. For OMP the inspected CLI form is:

For the [supplied-instructions diagnostic](README.md#supplied-instructions-diagnostic), do not use either stock request below or stage a native skill root. Both arms have empty catalogs. Use the exact bytes from `benchmark first-message`, verify the transferred neutral reference tree independently, and retain matched system prompts, tools and dispatch evidence. The stock OMP route is not qualified for this study.

For a revision comparison, use `benchmark first-message` verbatim, but stage
the native arm selected by `benchmark export`. Do not send the manifest, case
seed, prior results, version labels or receipt. The manifest marks grouped
prediction and tracking for two-file intake; other workflows use science-only
intake. An inspected missing answer leaf is a failure, while a lost or
unavailable inbox is unknown.

```bash
omp -p --mode json --model "$MODEL" --thinking "$EFFORT" --max-time 900 \
    --tools read,write,edit,bash,grep,glob --no-extensions --no-lsp --no-rules \
    --no-context-files --offline --no-title --session-dir "$PROTECTED_LOG_DIR" "$REQUEST"
```

Use an externally isolated tool backend and noninteractive worker permissions. `--offline` is not a network firewall. Pin `retry.enabled: false`, `retry.modelFallback: false`, `autolearn.enabled: false`, `memory.backend: off` and disable other discovery providers in the OMP overlay. Retain the actual startup inventory and tool list; a discrepancy makes the slot infrastructure-invalid. For a future eligible Claude worker use `-p`, `--model`, `--setting-sources project`, `--strict-mcp-config`, `--tools` including `Skill` and excluding `Agent`/`Task`, and stream-json logs. For a future Antigravity worker inspect `agy -p`, `--model`, `--print-timeout` and stream-json; those flags alone do **not** establish absent subagents or skills-only exposure. Pin provider configuration privately; never put tokens in commands, manifests or transcripts.

Copy `answer.json` (max 1 MiB) into a new assessor-controlled inbox with no participant-writable parent directories or symlinks. **For a handoff study, also collect `handoff.json` independently (max 16 MiB), even when the answer is absent or invalid.** Preserve the trusted constructor from the assessor's export, not a worker-edited script. Follow the [two-file intake and qualification procedure](README.md#optional-artifact-handoff-study) before destroying the worker. Never extract participant archives on the host or execute participant code. Retain operator-owned evidence and record elapsed time and terminal status. Wrong exposure, billing route, image or broken worker is infrastructure-invalid, not a win or a retry.
