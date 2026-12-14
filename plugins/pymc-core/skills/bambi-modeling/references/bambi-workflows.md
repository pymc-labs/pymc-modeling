# Bambi Workflows: Formulas, Priors, Predictions, and Interpretation

## Formula & Hierarchical Syntax (`formulae`)

- **Fixed effects & interactions:** `"y ~ x1 + x2 + x1:x2"` (or `x1 * x2` for main effects + interaction).
- **Centering / scaling:** Use `scale(x)` or standardize predictors explicitly so intercepts represent meaningful reference values and priors have unit scale.
- **Group-specific (random) effects:**
  - Varying intercept: `(1 | group)`
  - Varying intercept and slope (correlated): `(1 + x | group)` (uses LKJ/Cholesky or independent depending on syntax—verify `model.build(); print(model)`).
  - Uncorrelated intercept and slope: `(1 | group) + (0 + x | group)`.
  - `noncentered=True` (default) helps weakly informed groups avoid Neal's funnel; switch to `noncentered=False` if strong group-level data causes slow mixing or divergences under non-centering.
- **Splines:** `bs(x, df=...)` or `cr(x, df=...)` via `formulae` add **unpenalized** fixed-df spline bases for smooth nonlinear effects. Inside nonlinear links or on sparse groups, high-df or group-varying unpenalized splines can destabilize boundary predictions and response-scale slopes; validate spline extensions against simpler baselines with `az.loo` (pass `idata_kwargs={"log_likelihood": True}` to `model.fit(...)` or call `pm.compute_log_likelihood(dt, model=model.backend.model)`).
- **Distributional models:** Pass `bmb.Formula("y ~ x + (1 + x | group)", "alpha ~ (1 | group)")` (or `"sigma ~ x"`) to model both location and scale/shape/overdispersion as functions of predictors or groups. Common auxiliary parameter names are `sigma` (Gaussian/Student-t), `alpha` (Gamma/NegativeBinomial), and `kappa` (Beta). Always verify default links before fitting: `family="gamma"` defaults to `link={"mu": "inverse", "alpha": "log"}`, so pass `link={"mu": "log", "alpha": "log"}` explicitly when a log-mean link is intended.

## Prior Inspection and Overrides

Bambi constructs data-scaled default priors when `priors=None`. Always inspect
what Bambi built before trusting it:

```python
model = bmb.Model("y ~ x + (1 | group)", data=df, family="gaussian")
model.build()
print(model)
```

Override defaults with `bmb.Prior`:
- Common effect: `priors={"x": bmb.Prior("Normal", mu=0, sigma=1)}`
- Hierarchical group effect:
  ```python
  priors = {
      "1|group": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.5)),
  }
  ```
- Inspect `model.backend.model` to access the underlying `pm.Model` directly (e.g., for `pm.compute_log_likelihood` or inspecting PyTensor shapes).

## Predictions (`model.predict`) vs Interpretation (`bmb.interpret`)

- `model.predict(dt, data=new_df, kind="response_params")`: adds posterior draws of the conditional mean/distribution parameters (`mu`, `p`, etc.)—represents **epistemic uncertainty in the mean**.
- `model.predict(dt, data=new_df, kind="response")`: draws replicated new observations (`posterior_predictive`)—includes **aleatoric observation noise**. Never confuse the two when reporting prediction intervals!
- `bmb.interpret.comparisons(model, dt, contrast=..., conditional=...)`: computes average or conditional contrasts on the response scale with credible intervals.
- `bmb.interpret.slopes(model, dt, wrt=..., conditional=...)`: computes marginal slopes/elasticities with full posterior uncertainty.

## When to Graduate from Bambi to Raw PyMC

Bambi is ideal for GLMs, GLMMs, GAMs, and distributional regressions. Switch to
`pymc-modeling` / `pymc-extras` when you need:
- Measurement error in predictors or missing-data imputation models.
- Latent discrete variables / mixture marginalization (`pmx.marginalize`).
- Structural state-space models, GPs with custom kernels, or ODE likelihoods.
- Custom PyTensor likelihoods or cross-equation structural constraints.
