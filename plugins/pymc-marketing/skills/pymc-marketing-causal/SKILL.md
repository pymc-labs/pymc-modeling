---
name: pymc-marketing-causal
description: >-
  Specify and audit causal structure in Bayesian marketing models with
  PyMC-Marketing. Use for causal DAGs in MMM (causal_graphical_model), TBFPC
  causal discovery, identifying confounders vs mediators vs colliders, funnel
  mediation, handling spend/price endogeneity, and combining observational DAGs
  with lift tests.
---

# PyMC-Marketing: Causal Structure & Discovery

Prevent causal misattribution in marketing analytics by making structural
assumptions explicit before fitting observational models.

## Resolve compatibility first

Inspect installed `pymc_marketing.causal` and MMM `causal_graphical_model`
signatures (`import pymc_marketing.causal; dir(pymc_marketing.causal)`) before
running code.

## Core Causal Principles for Marketing

1. **Separate prediction from intervention.** High out-of-sample `R^2` in an
   MMM does **not** imply unbiased channel ROAS or valid budget-optimization
   counterfactuals.
2. **Classify every control variable against a DAG before including it:**
   - **Confounder** (affects both spend and sales, e.g., holiday demand surge,
     macro seasonality): **adjust for it** to block backdoor bias.
   - **Mediator** (caused by media and causes sales, e.g., TV -> branded search
     -> conversions): **do not naively control for it** when estimating total
     effect of the upstream channel. Choose the structural strategy to match the
     estimand:
     - *Total causal effect / ROAS / budget optimization:* omit the mediator
       from the outcome regression when only total effects are needed, or fit a
       joint structural mediation system (`media -> mediator`,
       `media + mediator -> outcome`) and propagate `do(spend)` through **both**
       direct and mediated paths (never hold the mediator fixed).
     - *Ex-ante interventional forecasting (future mediator unobserved):*
       simulate or marginalize future mediator draws forward from
       `media -> mediator` into `media + mediator -> outcome` under planned
       spend.
     - *Ex-post / nowcast conditional forecasting (mediator genuinely observed
       at prediction time):* condition on the observed mediator in the outcome
       equation, while noting that unmeasured mediator-outcome confounding
       remains an identification threat.
   - **Collider** (caused by both spend and sales, or post-outcome selection):
     **never condition on it**, as conditioning opens a spurious backdoor path.
3. **Treat causal discovery (`TBFPC`) as exploratory evidence, not ground truth.**
   Algorithmic structure learning (e.g., Target-first Bayes Factor PC) depends
   on faithfulness, causal sufficiency (no hidden confounders), and finite-sample
   thresholds. Always review discovered edges against domain physics and
   temporal ordering.
4. **Acknowledge unmeasured endogeneity.** When budget rules respond to
   unobserved demand expectations, observational DAG adjustment alone cannot
   guarantee unbiased ROAS—anchor with lift tests (`pymc-marketing-mmm`) or
   quasi-experimental designs (`causalpy-inference` when `causalpy` is installed).

## Workflow

1. **Draft the domain DAG** (DOT string / edge list) capturing temporal order:
   macro/seasonality -> media & pricing -> funnel intermediaries -> target KPI.
2. **Check adjustment sets** using `CausalGraphicalModel` / MMM DAG integration
   (`minimal_adjustment_set`) to verify which controls should enter the model.
3. **Optionally run `TBFPC` causal discovery** on pre-processed/lagged variables
   to surface candidate edges or hidden dependencies, checking sensitivity to
   Bayes factor thresholds and variable lag structures.
4. **Encode validated structure into the MMM** (e.g., passing
   `causal_graphical_model` to `MMM` or building explicit funnel equations) and
   check prior/posterior predictive behavior.
5. **Triangulate with experiments** whenever making high-stakes budget shifts.

## References

Read the reference only if you need detailed `CausalGraphicalModel` or `TBFPC`
implementation examples:

- [Causal DAGs, TBFPC discovery, and marketing endogeneity](references/causal-marketing.md)
