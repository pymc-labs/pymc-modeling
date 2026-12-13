# Do skill revisions improve PyMC ecosystem outcomes?

On each seeded modeling problem, compare three fresh agents: no PyMC Labs
skills, the previous release, and the candidate. Keep the model, reasoning
effort, tools, runtime and deadline fixed. Score the result against the
scientific objective, whether or not the agent opens a skill. Expose only the
13 canonical native skills, not plugin hooks, commands or subagents.

## What is measured

One seeded workflow per canonical skill; `python -m benchmark list` is the executable inventory. Inputs and answers change by seed. Each request specifies its data, assumptions, quantities, units, decision margins and JSON answer format. Library use is available, not a grading criterion. A correct analytic solution and an adequate numerical approximation can both pass. This measures ability to **use ecosystem knowledge to solve these problems**, not frequency of library calls, agent coding style, preference for a skill, or package performance.

| Area | Outcomes, not keywords |
|---|---|
| PyMC, priors, Bambi, Extras | Partially pooled and new-group predictions; prior calibration on the observable scale; group-aware formula-model response predictions; latent-state recovery and forecasting. |
| ArviZ, nutpie, PyTensor | Identify unreliable inference, select a sampler against a precision/cost constraint, diagnose and correct a shaped derivative numerically. |
| Marketing and CausalPy | Feasible MMM allocation under uncertainty, cohort-aware customer value, substitution in changing choice sets, distinguish causal identification from association, estimate an intervention contrast and assess the control design. |
| MLflow | Retrieve the right run artifact under explicit provenance constraints and reproduce its prediction, not simply quote a run name. |

A task is a probe, not exhaustive validation of that library. Today's prompts, graders and reference answers are public in this repository. The **seeded instances and assessor files must remain inaccessible to the worker**. New seeds reduce memorization of individual numbers; they do not rule out prior exposure to these task families. Rotate/add task families before interpreting long-term trends; never compare changing graders as if they were the same suite.

## Compare skill revisions

The offline controller accepts two Git refs in the assessor checkout. It
resolves them to commits, retains only committed skill snapshots in the private
study, and rejects identical exposure even when the commits differ. The
manifest also pins the controller and assessor environment, exact fixture
bytes by digest and participant identity. Use the same frozen manifest from
export through intake.

```bash
pixi run --locked -e extras python -m benchmark plan /private/revision-study \
  /private/identity.json --compare PREVIOUS_COMMIT CANDIDATE_COMMIT --seed 321
```

Add `"effort"` to the [identity fields below](#original-native-discovery);
use the actual resolved reasoning setting. The default assigns six cases per
workflow across all 13 workflows, 234 slots in total. Every block of six uses
all six orderings per workflow. Use `--tasks` and `--repeats` for targeted
regressions or smaller offline checks. The example seed is for regression.
For a held-out study freeze both full commit IDs first (moving refs are not
accepted), choose fresh private seeds not used for development, qualification
or a prior result, and record `--purpose held-out`. The purpose records
provenance; it cannot detect prior exposure to a case.

Export one slot at a time as below, but send `benchmark first-message RUN SLOT`
verbatim. All three arms get the same request and task inputs. For grouped
prediction and tracked-run recovery, collect `answer.json` and `handoff.json`
independently. For other workflows collect `answer.json` only. Always provide
the inspected inbox path even if a requested file is absent. A missing leaf
and an unavailable inbox have different scores.

Read `benchmark report RUN` per workflow. `science` measures correctness.
For grouped prediction and tracking, `handoff` measures downstream usability,
and the primary `joint` endpoint requires both. Tracking abstention requires
correct science and verified absence of a handoff, with portability inapplicable.
The report keeps eligible and abstention cases separate, including verified
absence as its own abstention component. Each endpoint compares
`previous_minus_control`, `candidate_minus_control`, and
`candidate_minus_previous` on the same assigned cases, keeping both tie types
and unknown outcomes. Missing-outcome bounds are not confidence intervals.
A missing control does not remove a known candidate-versus-previous result.
Neither ties nor six assigned cases establish equivalence or repeatability.

Before a live study, link each changed behavior to an outcome that would
detect its failure. Mark the rest as not assessed. For example, the grouped
handoff tests a reusable posterior's predictions, not whether the participant
constructed a named-dimension graph or chose a good GP prior. Workflows map
coverage, not attribution to the skill with that name. These are whole-release
effects on fixed synthetic cases. Never compare unmatched reports as a release
effect or pool the old protocols with a revision study. If graders or assessor
environments change, run a new matched comparison.

**No live route is currently qualified.** Follow the
[revision preflight contract](WORKERS.md#revision-preflight) before any
reservation. Exporting and offline grading do not prove live exposure or
authorize a launch.

## Protocol 5 (`outcomes-v3.1`): Expert open-ended modeling outcomes

Historical Protocols 1-4 remain intact as regression checks; their prescribed-model tasks saturate at 100% across arms and must not be used to claim skill effectiveness.

Protocol 5 (`outcomes-v3.1`) evaluates eight expert multi-regime modeling outcome families spanning all 13 canonical skills inside kernel-enforced read-only workspaces (`--ro-bind` on `TASK.md`, `inputs/`, and staged skills; writable `output/`). Submitted artifacts are graded in an isolated `python -I` assessor subprocess (resource limits, network and subprocess guards) without ever executing participant code on the host.

Grading uses a **two-tier evaluation contract** built on **five non-dogmatic pillars**:

- **Tier A (hard pass/fail):** Genuine probabilistic inference verified from persisted `output/inference.nc` (`posterior` and `sample_stats` groups), natural-scale prior predictive discipline on greenfield modeling tasks, independent MCMC faithfulness on `<= 25` decision-critical estimands (`0` divergences, rank-normalized R-hat `<= 1.015`, bulk ESS `>= 400`, tail ESS `>= 300`, `MCSE / SD <= 0.06`), domain-appropriate model criticism and leakage-free validation, reproducibility, and scientific/decision accuracy.
- **Tier B (unprompted workflow-quality scorecard):** Non-leaking telemetry (`workflow_by_arm` and `tier_b_score`) measuring unprompted prior/posterior predictive checks, `log_likelihood` storage, ArviZ diagnostics, `nutpie` and `pymc.dims` adoption, and modern `DataTree` bracket indexing on PyMC 6+ runtimes without gating Tier A pass/fail.

| Task ID | Runtime | Targeted skills and expert failure modes |
|---|---|---|
| `hsgp-scale-and-prior-sensitivity` | `core` | Large-N (`n = 1,500`) HSGP gap/extrapolation + alternative-prior sensitivity; sparse `p > n` non-conjugate overdispersed count shrinkage (`inference.nc` required) |
| `extras-statespace-and-marginalization` | `extras` | Structural state-space forecasting with missing blocks; 3-state HMM marginalization and regime recovery; strongly correlated non-funnel geometry (`nutpie` low-rank adaptation or reparameterization) |
| `marketing-mmm-causal` | `marketing` | Multidimensional (`geo x channel`) MMM with simultaneous confounder, mediator, and collider DAG, lift-test calibration, and risk-adjusted budget optimization |
| `marketing-choice-clv` | `marketing` | New-product launch cannibalization (`MVITS`) net-incremental decisioning; chronological RFM CLV (`ParetoNBD` + `GammaGamma`) with spend-frequency independence audit |
| `bambi-distributional-loo` | `core` | Bambi hierarchical distributional/heteroscedastic regression with high-leverage heavy tails triggering `Pareto-k > 0.7`, LOO/stacking comparison, and marginal group slopes |
| `pytensor-dims-and-custom-ops` | `core` | Multi-axis `pymc.dims` panel with out-of-sample `pm.set_data` coordinate updates; nonlinear `pytensor.scan` multi-step rollout; non-elementary implicit response law requiring custom PyTensor `Op` VJP + Numba lowering |
| `causalpy-identification-audit` | `causalpy` | Synthetic Control valid identification, genuinely unidentifiable non-parallel structural-break violation, and Difference-in-Differences with calibrated placebo checks |
| `mlops-restoration-audit` | `marketing` | De-leaked MLflow tracking and fresh-scope restoration of a `pymc-marketing` MMM on natural USD scale, `inference.nc` persistence beyond `autolog()`, and PII tracking governance |

```bash
pixi run --locked -e extras python -m benchmark list-outcomes
pixi run --locked -e extras python -m benchmark plan /private/outcomes-study \
  /private/identity.json --outcomes --compare PREVIOUS_COMMIT CANDIDATE_COMMIT --seed 321
python -m benchmark.runner.campaign ASSET_DIR --runtime-dir WORKER_RUNTIME_DIR --purpose held-out
```

## Historical two-arm protocols

Keep the original native-discovery, fixed native handoff, and direct-supply
studies reproducible. None is a workaround for revision-study live
qualification. The legacy five-task injected-prompt benchmark used different
tasks and rubrics; its scores are not a no-skills baseline here.

### Original native discovery

Use Python 3.13+ in a project environment from the root of this checkout (e.g. prefix the examples with `pixi run --locked`). The controller has no model credentials and never launches a model or executes a submission. The operator provisions a separate disposable participant worker: see [Worker provisioning and native discovery](WORKERS.md) **before reserving a slot**. Never give the worker a checkout, controller path, grader, another worker's outputs, API keys, user-level skills, or network access to benchmark source. A worker directory on this same workstation is not isolation.

1. Freeze the design **before** running either arm. Use a fresh assessor-private directory, a private random study seed, and a JSON identity file with exactly these fields. Values below describe what to record; use the actual immutable identities, not these descriptions.

   ```json
   {"harness":"claude", "harness_version":"exact CLI version", "model":"exact resolved model ID", "runtime":"worker image digest including participant package lock", "tool_policy":"digest of worker tool, permission and isolation policy", "billing_route":"confirmed subscription-only account/route, no credentials"}
   ```

   ```bash
   python -m benchmark plan /private/study /private/identity.json --seed 321 --pilot
   python -m benchmark export /private/study s0001 /transfer/worker-1
   ```

   `--pilot` schedules one prior-elicitation and one CausalPy pair, alternating which arm goes first: four slots, one harness, model and billing route. Pin each task's compatible runtime in `identity.runtime` (one common image or a map from profile to immutable image, described in [WORKERS.md](WORKERS.md)). The two arms of a task use the identical runtime. Example seed is public; do not use it for an actual study. Without `--pilot`, `--tasks` selects workflows (default all) and `--repeats` selects independently generated matched instances per task. A larger study is a separate decision. Use separate manifests for different models or harnesses.

2. Transfer **only** that export to the clean worker, collect the *effective* exposure and isolation preflight without a model call, and retain evidence outside the worker. Do not reveal the slot ID, paired seed, reference answer or treatment label in the prompt. If effective inventory, billing protection, or exclusion of other resources cannot be established, **do not launch**. A Team login or CLI flag is not evidence of disabled overages. The `start` command checks a **trusted operator's attestations**, not the provider's billing status. Example control attestation:

   ```json
   {"identity":{"harness":"claude", "harness_version":"exact CLI version", "model":"exact resolved model ID", "runtime":"worker image digest including participant package lock", "tool_policy":"digest of worker tool, permission and isolation policy", "billing_route":"confirmed subscription-only account/route, no credentials"}, "discovered_skills":[], "isolated_worker":true, "subscription_only":true, "no_hooks_commands_or_subagents":true, "preflight_reference":"immutable operator record ID"}
   ```

   In treatment, `discovered_skills` must instead contain the sorted canonical names actually observed in the effective inventory. Record harness built-ins separately; they must be identical across arms, with delegation disabled. Do not manufacture an effective inventory from `benchmark list`. Retain a redacted record of the command, worker image, available tools and before/after inventory. Do not put authentication secrets or private transcripts in Git.

3. Reserve immediately before the single eligible launch. This consumes the slot; never relaunch it, even if no answer comes back. On the worker present only the instruction to complete `TASK.md` and write `answer.json`. Stop after **900 seconds**. No carryover chat, fixes after grading, bespoke hints, or model preflight. Transfer only a bounded regular answer file to operator custody (max 1 MiB). Use a distinct clean worker for every slot.

   ```bash
   python -m benchmark start /private/study s0001 /private/preflight-1.json
   python -m benchmark finish /private/study s0001 submitted --seconds 204 --reference evidence/run-1 --answer /private/intake/1/answer.json
   python -m benchmark report /private/study
   ```

   Repeat in manifest order. A timeout, agent error or eligible attempt without a valid answer fails. If prerequisites are missing **before reservation**, use `finish ... unavailable`; this and `start` are mutually exclusive. If the worker or isolation fails **after reservation**, use `finish ... infrastructure`. Both require incident evidence and produce unknowns, not failures. Neither is appropriate for a poor answer or a missed deadline. Keep the private manifest, preflight, original answer and sanitized evidence together. An interruption after reservation leaves an unresolved slot; investigate rather than retrying. Run the trusted controller on a local POSIX filesystem with working file locks. The operator enforces isolation, resource limits and launch count on the worker.

### Optional artifact handoff study

`python -m benchmark plan /private/handoff /private/identity.json --seed 0 --handoff` freezes six matched pairs: three grouped-modeling problems and three tracking problems. This **public qualification schedule** is not a blinded population sample. Do not reuse it as evidence of general improvement. The other eleven workflows and the original scientific graders do not change.

For this protocol give both arms the identical request: **Follow TASK.md and return the requested files.** Transfer `answer.json` (1 MiB) and `handoff.json` (16 MiB) independently into operator custody; on `finish ... submitted` pass `--answer` and `--handoff-file` for the files received. An absent, malformed or unsafe artifact fails only its own score. The extras PyMC environment is required on the **assessor** for the supplied predictor. The assessor consumes numeric JSON in a fresh process, not participant code or a tracking store.

Read science under each task’s original keys and portability under `handoff`. Compare both-pass and both-fail ties as well as discordances. One tracking fixture has no eligible run: keep its science pair and omit both arms from the portability denominator. Wrong run and failed reload have distinct reasons; selecting the wrong run can cause both scores to fail and is not two independent failures of modeling ability. A consumer infrastructure fault is unknown, not a bad fit.

**No participant launch on the stock pilot route.** Before credentialed preflight, independently demonstrate native discovery in both arms with hint inference suppressed, prevention and purpose-labeled accounting of auxiliary model requests from startup through shutdown, subscription protection with no fallback, and owner authorization. An attestation, a primed hint cache, `--offline`, or a matching prompt hash is not proof.

Only after that review, place its decision in the assessor-private `handoff-qualification.json` next to `manifest.json`: `decision` must be `approved`, `manifest_sha256` must identify the exact assignment bytes, `purpose_ledger` and `zero_auxiliary_requests` must be true. Include nonempty `accounting_reference`, `protected_route_reference` and `owner_authorization_reference`. Pin the qualification file’s exact bytes as `handoff_qualification_sha256` in each slot’s preflight. The controller checks binding and approval, not the truth of an operator’s evidence. Tracking reports also count the run selected in the **science answer** separately from the received artifact’s identity, including when that artifact is missing.

### Supplied-instructions diagnostic

`python -m benchmark plan RUN IDENTITY --seed PRIVATE_SEED --supplied` assigns six grouped-prediction cases and six tracked-run cases (four eligible, two abstentions); both arms get every case. The randomly balanced order supports a fixed-case randomization test. Do not select seeds using outcomes. This evaluates **receiving the relevant instructions**, not installing the plugin, native API choice, or compared harnesses.

Use the protected subscription route only after independent qualification. Stock OMP has not qualified. Transfer each `export` to a clean isolated worker **without native skills in either arm**. Send `python -m benchmark first-message RUN SLOT` stdout verbatim as the first user message, not as a file the agent might never open. Record observed `first_message_sha256` from dispatch bytes and `references_sha256` from the worker's actual neutral `references/` tree (`fixture_id` on relative names and bytes; empty mapping in control). Compare to the assignment at `start` in addition to the qualification receipt described above. Keep the per-request ledger through shutdown. Mark a contaminated dispatch as infrastructure, never retry. No pilot logs, assignment metadata, timestamps, case keys or reference answers go in the worker prompt.

Always pass the real assessor inbox path `--handoff-file .../handoff.json` to `finish` for a submission, even when that file is absent. On an abstention the joint score requires a correct abstention **and verified absence**; an extra file counts against it, not against the original scientific grade. Omitting the path is not a verified absence. Read `joint` as the primary endpoint; keep science and handoff separate to locate failures. The exact two-sided test enumerates 20 balanced first-arm allocations per workflow; its smallest possible p-value is 0.10. This is a diagnostic screen, not proof of equivalence or a population efficacy estimate.

Both `--answer` and `--handoff-file` must name inspected leaves in trusted, operator-owned inbox directories. Preserve evidence of a rejected or non-regular extra handoff: a known-present leaf is not an abstention. Never drop it during transfer and report an empty directory as verified. If transfer or observation fails, record infrastructure instead. A verified absent leaf in an available inbox is distinguishable from a lost inbox or an unspecified path.

**Diagnose before revealing arms.** Give an independent assessor only `python -m benchmark blind-packet RUN` and, when needed, matched redacted deliverables keyed to its opaque IDs. Do not supply the manifest, slot order, skill references, arm-bearing transcripts or comparative report. Freeze per-case findings (ID, observable failure, evidence, uncertainty) before joining back to slots: `case_id = SHA256(UTF8(manifest_sha256 + ":" + slot_id))`. Then compare both arms by workflow and, for tracking, by eligibility. For two or more distinct treated fixtures sharing a failure, cite the instruction passage or omission, identify whether controls also failed, and propose a new held-out regression case. Mark the explanation as a hypothesis. Single failures are leads. Format-only failures do not show native MLflow restoration or PyMC modeling guidance was wrong; mark unexercised features not assessed. For all-pass/all-fail ties, revisit task difficulty before revising a skill.

## Read the report

For each task separately, the observed difference is `(skills-only wins − control-only wins) / known pairs`, including ties in that denominator. Also inspect each arm's pass/fail/unknown counts, total scheduled pairs and sharp worst-/best-case differences over **all** assigned pairs. The bounds vary only the unknown binary outcomes; they are **not** confidence intervals. All-fail ties, all-pass ties, and unknown outcomes have different implications even when a headline difference looks similar. Reports never combine different models, harnesses or task mixes. One pair per task offers no estimate of repeatability. For an inferential follow-on, predeclare the population, independent replicate count, aggregation weights and uncertainty analysis before launching it.

Local verification (no agents, tokens or judge): `pixi run --locked -e extras python -m pytest -q tests/test_benchmark_*.py`. This environment includes the ArviZ/PyTensor numerical comparisons. The optional native MLflow round-trip test needs its own MLflow 3.16.1 environment; without MLflow it is reported as skipped. These tests and reference answers demonstrate the mechanics, not a positive treatment effect. There are no live results bundled with this release.
