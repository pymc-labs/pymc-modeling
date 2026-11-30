# Discrete Choice Models in PyMC-Marketing

## Data Shape, Outside Option, and Identification

Discrete choice utilities are identified only up to **level** (adding a constant
to every alternative leaves choice probabilities unchanged) and **scale**
(error variance is fixed by the Gumbel scale in logit models):

- **Reference / outside option:** Always designate a reference alternative (e.g., `"none"` / outside good or a baseline SKU) whose alternative-specific constant (ASC) is fixed to `0`. Estimating an unconstrained intercept for every alternative creates an exact ridge and sampling failures.
- **Attribute scaling:** Scale price and continuous features to `O(1)` before setting priors so `Normal(0, 1)` or `Normal(0, 2)` priors imply plausible utility differences rather than saturated softmax probabilities (`0` or `1`).
- **Formula / column contracts:** Inspect `help(MNLogit)` / `help(NestedLogit)` in the installed release for exact `choice_df`, `utility_equations`, `depvar`, and `covariates` arguments.

## Model Selection & Pitfalls

### `MNLogit` (Baseline)
- Imposes Independence of Irrelevant Alternatives (IIA): removing or repricing one alternative shifts share to all other alternatives in strict proportion to their existing shares.
- Useful for rapid prototyping, prior checks, and benchmarking against richer models via PSIS-LOO (`arviz-diagnostics`).

### `NestedLogit`
- Groups similar alternatives into nests so substitution is stronger within a nest than across nests.
- Check posterior support of nest dissimilarity/lambda parameters: values near `1` collapse to `MNLogit`; values `<= 0` or `> 1` violate random-utility consistency (globally).

### `MixedLogit` & Willingness-to-Pay (WTP)
- Allows taste coefficients to vary across individuals (`beta_i ~ Normal(mu, sigma)`).
- **WTP ratio caution:** Computing `WTP = -beta_attribute / beta_price` when `beta_price` has posterior mass near or crossing `0` yields Cauchy-like exploding tails! If economic theory guarantees negative price sensitivity, parameterize `beta_price` strictly negative (e.g., `-LogNormal` or `-HalfNormal`) or report WTP in preference-space carefully with bounded quantiles.

### `MaxDiff`, `ConsiderationSet`, and Bayesian `BLP`
- **MaxDiff:** Check that each respondent/task has distinct best and worst choices and balanced experimental design coverage across items.
- **BLP:** Requires valid price instruments (e.g., cost shifters, BLP-style competitor product characteristics) to identify price elasticity under unobserved quality shocks; check instrument strength before trusting price elasticities.

## Counterfactual Interventions

- Always apply product removals, new-product introductions, or price changes using the model's `apply_intervention(...)` / posterior predictive methods rather than plugging posterior means into softmax formulas (Jensen's inequality biases nonlinear choice shares!).
- Report posterior distributions of market share changes, diversion ratios, and revenue impact.
