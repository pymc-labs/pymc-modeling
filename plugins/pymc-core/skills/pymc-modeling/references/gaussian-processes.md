# Gaussian processes: choose the target before the approximation

Declare input/output units, observation noise, dependence and whether predictions
concern latent f or future noisy y. A GP prior does not eliminate grouping,
temporal leakage or extrapolation assumptions. Use `X.shape=(n,input_dim)` even
in one dimension, and retain training transformations for new inputs.

## Choose the formulation

| Interface | Scientific and computational meaning |
|---|---|
| Marginal | Gaussian observations integrated over latent f; exact Gaussian conditioning conditional on hyperparameters. Random hyperparameters still require inference. |
| Latent | Explicit latent GP with any appropriate likelihood. `conditional` conditions on f, not directly on noisy y. `n_outputs` repeats independent GPs, not cross-output covariance. |
| MarginalApprox | DTC/FITC/VFE inducing approximations for Gaussian observations; VFE objective differs from an exact likelihood. Use this name, not deprecated MarginalSparse. |
| HSGP | Finite Laplacian eigenbasis with spectral weights on a bounded domain; attach the actual likelihood. |
| HSGPPeriodic | One-active-dimension Fourier basis for a Periodic kernel instance; amplitude is separate `scale`, not an arbitrary product kernel. |
| LatentKron, MarginalKron | Exact separable covariance on a full Cartesian training grid; prediction inputs need not form a grid. Do not invent a grid for irregular data. |
| TP | Student-t process with joint tail dependence, not a GP with independent robust observation noise. |

There is no universal exact-GP observation-count cutoff. Dense Cholesky is O(n³)
time/O(n²) storage; inducing algebra commonly costs O(nu²+u³). An HSGP multiplication
costs O(nM), M=product(m), but Gaussian coefficient conditioning can cost
O(nM²+M³). Latent sampling geometry, prediction covariance and stored arrays also
matter. Measure actual build/compile, gradients, inference and prediction.

## Mean and covariance assumptions

Lengthscales have input units; amplitude has latent-function units, and Gaussian
observation noise has response units. Use either `ls` or `ls_inv`, and match
anisotropic scales to `active_dims`. Validate finite inputs, symmetry, diagonals
and PSD. Jitter is a numerical stabilizer, not noise or a repair for an invalid
covariance.

| Kernel/mean family | Interpretation and caution |
|---|---|
| mean.Zero/Constant/Linear | Centering, level or extrapolating trend. Mean and long-scale GP can be weakly identified. Custom Mean must return correct shape. |
| ExpQuad | Infinitely smooth stationary prior; eta² multiplies variance. |
| Matern12/32/52, Exponential | Different roughness. PyMC 6.3.1 Exponential is exp(-r/2), Matern12 exp(-r); ls is not numerically interchangeable. |
| RatQuad | Positive-alpha scale mixture of squared exponentials, not general nonstationarity. |
| Constant, WhiteNoise | Shared random offset versus diagonal sigma². Avoid double-counting likelihood noise; cross-input WhiteNoise calls return zero even at repeated coordinates. |
| Linear, Polynomial | Nonstationary covariance. Nonnegative integer elementwise powers preserve PSD; arbitrary real powers need not. |
| Cosine, Periodic, WrappedPeriodic, Circular | Distinct periodic/circular assumptions. Periodic uses exp(-sin²(pi*delta/T)/(2*ls²)); conventions elsewhere differ. Circular uses geodesic distance and documented tau>=4. |
| WarpedInput, Gibbs, ScaledCov | Validate warps, positive local lengthscales or nonnegative response scaling at train/test inputs. Gibbs in 6.3.1 accepts one active dimension. ScaledCov scales both input locations. |
| Coregion | B=W W.T+diag(kappa) or explicit PSD B. Validate integer task labels before the implementation casts them. |
| Kron | Product over separate input blocks with ordering matching `pm.math.cartesian(*Xs)`. |
| Add/Prod/Exponentiated | Sum kernels model sums of independent functions; product kernels do not mean products of GP draws. Use callable kernel interface; inherited `.full`/`.diag` can be abstract. |

BaseCovariance/Covariance/Stationary are extension contracts, not ready-made priors.
Provide full/diagonal behavior and required spectral implementation. A valid dense
kernel need not support HSGP: PyMC 6.3.1 supplies power spectra for ExpQuad,
Matern32/52 and RatQuad; compatible stationary sums and scalar amplitudes work,
but arbitrary covariance products lack a generic spectral implementation. Periodic
has separate Fourier coefficients. Do not switch kernels merely to compile.

## Hyperparameter priors

For a new smooth, nonperiodic effect, start with **Matérn-5/2** rather than ExpQuad
unless infinite differentiability is scientifically justified. This is a practical
starting assumption, not a universal kernel or a way to hide sampler failures.
Choose roughness and prior scales before selecting a computational approximation.

1. **Keep interpretable units.** Rescale years, distances or currency to convenient
   units without losing their meaning; retain transformations for prediction.
   Transform lengthscale thresholds with the inputs. A lengthscale is not a period,
   and its correlation-distance interpretation depends on the kernel convention.
2. **Suppress unresolved short scales.** At distinct inputs, very short stationary
   lengthscales approach independent GP values and can compete with observation
   noise. Below the effective resolution, changing the lengthscale barely changes
   the likelihood. Positive support alone does not fix this. Elicit a threshold
   `ell_lower` and a small probability `P(ell < ell_lower) = p_short`, using both
   input resolution and scientific knowledge of plausible variation. Do not
   mechanically use the smallest pairwise gap; repeated inputs remain correlated.
   This is a tail constraint, not a hard truncation.
3. **Choose the right tail deliberately.** A Matérn penalized-complexity (PC) range
   prior suppresses tiny scales while retaining a heavy right tail, allowing
   nearly constant functions over the observed domain. A suitably calibrated
   inverse-gamma prior can also suppress implausibly long scales when justified;
   its tail depends on its shape. Elicit/check quantiles rather than copying
   parameters. Neither family alone establishes that an effect is present.
4. **Separate the level from the effect.** At very long scales, a stationary GP
   approaches a shared random offset and can compete with an intercept or trend.
   Inspect this geometry. Remove redundant components, impose a scientifically
   appropriate centering constraint with consistent prediction semantics, or
   justify an upper-tail restriction. A zero mean function does not constrain
   realized GP values to sum to zero. A flat GP is not necessarily a zero effect;
   allow small amplitude as well when absence of an effect is plausible.
5. **Regularize amplitude and noise too.** Elicit amplitude in latent-function
   units and noise from the measurement process. For Matérn models on bounded
   domains, amplitude and lengthscale can remain weakly identified separately
   even when the fitted function is precise. More densely spaced observations
   alone need not resolve this; observing variation over a wider domain can help.

### One-dimensional Matérn PC prior

For a fixed-smoothness, one-input-dimension Matérn GP, an exponential prior on
`z = ell**(-1/2)` gives the PC lengthscale prior:

\[
z\sim\operatorname{Exponential}(\lambda),\qquad
\lambda=-\log(p_{\mathrm{short}})\sqrt{\ell_{\mathrm{lower}}},\qquad
P(\ell<t)=\exp(-\lambda/\sqrt{t}),\quad t>0.
\]

The calibration is directly on PyMC's `ls`. The paper defines the Matérn range
as `rho = sqrt(8*nu)/kappa`, whereas PyMC uses `kappa = sqrt(2*nu)/ls`, so
`rho = 2*ls`: convert a paper-range threshold with `ell_lower = rho_lower/2`.
Do not silently reuse this one-dimensional derivation for anisotropic kernels or
other kernel families. The transformed construction uses built-in PyMC
distributions, so it needs neither a custom density/Jacobian nor an assumed
pymc-extras PC-prior API.

The talk's age example uses `ell_lower=5` years and `p_short=0.025`; five years
encodes a smoothness judgment, not a universal data-resolution rule. These are
illustrative, not defaults. Supply finite `X.shape=(n, 1)` in years and `y`, plus
an externally justified `known_baseline`, positive amplitude threshold
`eta_upper` and noise scale `noise_scale` in response units. The amplitude tail
probability below is also illustrative. This Gaussian example leaves out an
additional intercept to avoid duplicating the GP's random level.

```python
import numpy as np
import pymc as pm

ell_lower = 5.0
p_short = 0.025
p_large_eta = 0.05

# Ordinary tensors match the positional pm.gp covariance interface.
with pm.Model(coords={"obs": np.arange(len(X))}) as model:
    ell_inv_sqrt = pm.Exponential(
        "ell_inv_sqrt", lam=-np.log(p_short) * np.sqrt(ell_lower)
    )
    ell = pm.Deterministic("ell", ell_inv_sqrt**-2)
    eta = pm.Exponential("eta", lam=-np.log(p_large_eta) / eta_upper)
    sigma = pm.HalfNormal("sigma", sigma=noise_scale)
    covariance = eta**2 * pm.gp.cov.Matern52(1, ls=ell)
    gp = pm.gp.Marginal(
        mean_func=pm.gp.mean.Constant(known_baseline), cov_func=covariance
    )
    gp.marginal_likelihood("y", X=X, y=y, sigma=sigma, dims="obs")
    prior = pm.sample_prior_predictive(draws=200, random_seed=42)
```

`Marginal` integrates out the latent function. For unconditional function draws,
use a separate prior-check model, recreating the same hyperpriors rather than
reusing random variables from the fitted-model graph. Supply a finite, ordered
`X_grid.shape=(n_grid, 1)` covering training and intended prediction inputs in the
same units and with the same transformations. Do not use `Marginal.conditional`
for this check: it conditions on the stored training responses.

```python
with pm.Model(coords={"grid": np.arange(len(X_grid))}) as prior_check_model:
    ell_inv_sqrt_check = pm.Exponential(
        "ell_inv_sqrt", lam=-np.log(p_short) * np.sqrt(ell_lower)
    )
    ell_check = pm.Deterministic("ell", ell_inv_sqrt_check**-2)
    eta_check = pm.Exponential("eta", lam=-np.log(p_large_eta) / eta_upper)
    sigma_check = pm.HalfNormal("sigma", sigma=noise_scale)
    gp_prior = pm.gp.Latent(
        mean_func=pm.gp.mean.Constant(known_baseline),
        cov_func=eta_check**2 * pm.gp.cov.Matern52(1, ls=ell_check),
    )
    f_grid = gp_prior.prior("f_grid", X=X_grid, dims="grid")
    pm.Normal("y_grid", mu=f_grid, sigma=sigma_check, dims="grid")
    function_prior = pm.sample_prior_predictive(draws=200, random_seed=42)
```

This model has no observed variables: both latent and noisy grid draws are in
`function_prior["prior"]["f_grid"]` and `function_prior["prior"]["y_grid"]`.

Check the achieved lower-tail probability and `P(eta > eta_upper)`, not only the
parameter densities. Draw latent functions as well as noisy observations on an
ordered grid spanning training and intended prediction inputs; inspect plausible
wiggles, amplitudes, contrasts and extrapolation. Vary defensible thresholds,
tail probabilities and amplitude priors in sensitivity checks. Do not choose
priors just to obtain a preferred fitted curve or a favorable sampling result.

For HSGP, validate the approximation over the prior's plausible short scales
and long, nearly constant functions, not only one fitted lengthscale. A soft
lower-tail threshold is not a guaranteed minimum lengthscale for choosing `m`.

## Exact prediction and uncertainty

```python
# X, y, Xnew and hyperparameter values are supplied by the project.
with pm.Model() as model:
    gp = pm.gp.Marginal(cov_func=eta**2 * pm.gp.cov.Matern52(X.shape[1], ls=ell))
    gp.marginal_likelihood("y", X=X, y=y, sigma=sigma)
    mean_f, cov_f = gp.predict(Xnew, point=hyperparameter_point)
```

For fixed mean m and covariance K,

\[
\mu_*=m_*+K_{*X}(K_{XX}+\sigma^2I)^{-1}(y-m_X),\qquad
V_*=K_{**}-K_{*X}(K_{XX}+\sigma^2I)^{-1}K_{X*}.
\]

Use linear solves, not materialized inverses. Independent future noise adds
sigma² I; match jitter placement for tight checks. A point-conditioned prediction
is not hyperparameter-integrated uncertainty. For random hyperparameters, fit/save,
create `gp.conditional("f_new",Xnew=...)` and generate posterior predictions for
each draw. Averaging covariances alone omits covariance of conditional means.

`given` for Latent uses X/f; Marginal uses X/y/sigma. Additive component conditioning
also needs the total gp, and component posteriors are generally dependent. A joint
GP observation density does not automatically supply valid rowwise LOO; define
the held-out unit and conditioning target.

## Inducing points

Choose Xu from training input geometry, never held-out responses. The k-means
utility needs sensible units, nondegenerate columns and controlled randomness.
With `Q=K_Xu K_uu^-1 K_uX`, DTC uses Q+sigma²I, FITC adds diag(K_XX-Q), and VFE
uses the DTC Gaussian objective minus trace(K_XX-Q)/(2 sigma²). VFE is represented
by a Potential: prior simulation cannot turn it into a generative likelihood or
one pointwise observation factor. Fixed-hyperparameter DTC/VFE predictions can
agree while their hyperparameter objectives differ.

## HSGP domain and truncation

Choose a boundary covering training and intended prediction inputs before fitting.
The first training range midpoint becomes the retained center. L is half-width;
c scales training half-range. Supply exactly one of L/c and one m/L per active
dimension. Do not recenter on prediction inputs. Finite output at/outside the
boundary is not valid extrapolation.

In PyMC 6.4.0, `boundary` selects the HSGP eigenbasis edge conditions.
The conditions apply to the GP residual around its mean function, not to the mean function itself.

- `"dirichlet"`, the default, fixes that residual to zero at both edges.
- `"neumann"` fixes its normal derivative to zero and includes a constant mode.
- The mixed choices are `"dirichlet-neumann"` and `"neumann-dirichlet"`.
  Their names give the conditions at the negative and positive edges, respectively.

A single string applies to every active dimension. A sequence assigns one condition per active dimension.
Choose these edge assumptions from the scientific model, not only from numerical convenience.
Padding can reduce unwanted edge effects inside the domain. A different boundary condition does not remove finite-basis error.

```python
with model:
    gp = pm.gp.HSGP(
        m=basis_counts, L=domain_halfwidths, cov_func=covariance,
        boundary="dirichlet",
    )
    f = gp.prior("f", X=X)
    # Attach the project's observation likelihood before fitting.
    f_new = gp.conditional("f_new", Xnew=Xnew)
```

`prior_linearized(X)` returns phi/sqrt_psd, without a mean function:
`f=mean(X)+phi@(beta*sqrt_psd)` for standard-Normal beta. Reuse coefficients,
center, boundary and covariance convention when updating data. Centered versus
non-centered coefficients is a geometry choice. Avoid deprecated `drop_first`
as an automatic identification fix.

Compare covariance, latent means and uncertainty over plausible lengthscales and
training/interpolation/extrapolation inputs, varying m and L together. Larger L
at fixed m reduces spectral resolution. Errors unchanged when m rises can indicate
boundary padding, not basis implementation; widening L alone can worsen truncation.
An exact finite-basis Gaussian posterior is still not the infinite-basis GP.
Heuristic m/c recommendations are starting points, not accuracy guarantees.

## Version-specific numerical checks

Before relying on the following interfaces, compare against an independent
formula and inspect the installed source; these cautions do not assert current
versions retain the same implementation.

- **HSGPPeriodic:** PyMC 6.5.0 fixed `HSGPPeriodic` to match `Periodic` (`cov.Periodic` exponent and weights) and added `approx_hsgp_periodic_m` (`m = ceil(1.86 / ls) + 1`). On pre-6.5 releases, verify exponent and variance-versus-SD weights (`a=1/(4*ls²)` and `(2 if j>0 else 1)*ive(j,a)` for `Periodic`, taking square roots for standard-Normal coefficients), and re-fit pre-6.5 `HSGPPeriodic` models after upgrading. Internal agreement of two public paths does not establish fidelity to the declared covariance, and a fixed period assumes scientific stability under extrapolation.
- **TP:** if the prior uses MvStudentT scale K, conditional scale is
  `(nu+beta)/(nu+n)` times the Schur complement. A covariance-parameterized formula
  with minus-two terms cannot be passed unchanged as scale. Independent univariate
  t coordinates rotated by Cholesky do not generally yield the same elliptical
  multivariate t as a shared random mixing scale; check reparameterized priors.
- **MarginalKron noisy predictions:** verify observation noise contributes sigma²,
  not sigma, in full/diagonal covariance and conditional builders.

`util.stabilize` only adds jitter. `plot_gp_dist` requires ordered input and an
explicit interval interpretation. Latent/HSGP objects use their latent interfaces, not
unimplemented inherited `predict`/`marginal_likelihood` methods.

Sources: [GP API](https://www.pymc.io/projects/docs/en/stable/api/gp.html),
[GP implementation](https://github.com/pymc-devs/pymc/blob/v6.5.0/pymc/gp/gp.py),
[covariances](https://github.com/pymc-devs/pymc/blob/v6.5.0/pymc/gp/cov.py),
[HSGP in 6.5.0](https://github.com/pymc-devs/pymc/blob/v6.5.0/pymc/gp/hsgp_approx.py),
[HSGP methodology](https://arxiv.org/abs/2004.11408),
[Bill Engels, Actually using GPs in practice with PyMC, PyData Seattle 2025](https://www.youtube.com/watch?v=OBK_rgcY56I),
[Fuglstad et al., Constructing Priors that Penalize the Complexity of Gaussian Random Fields, Theorem 2.6](https://arxiv.org/html/1503.00256v3#S2).
