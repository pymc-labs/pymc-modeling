---
name: pytensor-workflows
description: >-
  Build, differentiate, compile, and debug explicit PyTensor symbolic graphs.
  Use for custom differentiable Ops, backend lowering (Numba/JAX/PyTorch/MLX),
  scan or vectorization, symbolic shape/broadcasting/dtype errors, sparse or
  special numerics, symbolic RNG state, and graph profiling—skip for routine
  PyMC model builds.
---

# PyTensor workflows

Express the intended calculation, then verify its values, shapes, derivatives,
and state transitions.

## Establish the contract

1. Use the project's existing environment. Check installed PyTensor and relevant
   backend versions before choosing an API; development builds may differ.
2. State input/output shapes, axis meanings, dtypes, support, and mutable or
   random state. Named axes are not automatically coordinate-indexed arrays.
3. For new PyMC models, prefer `pymc.dims` with named `pytensor.xtensor`
   operations when the installed versions support the workflow. Use positional
   tensors for established graphs or concrete operator, integration or backend
   limitations; state the reason and make conversion boundaries and axis order
   explicit. Prefer supported built-in operations to an unnecessary custom Op.
   Preserve the scientific calculation when diagnosing compiler limitations.
4. Check version-appropriate [official documentation](https://pytensor.readthedocs.io/)
   and installed source when a signature or backend limitation is uncertain.
5. Define an independent numerical or analytic reference and meaningful failure
   cases before executing the example.

## Select the relevant workflow

- [Shapes and structured computation](references/shapes.md): dimensions,
  broadcasting, indexing, vectorization, arithmetic/reductions, and control flow.
- [Numerical, sparse, and spectral computation](references/numerics.md): stable
  numerical formulations, sparse structure, special functions, and spectral
  operations with explicit restrictions.
- [Symbolic randomness](references/random.md): seeds, RNG state updates,
  shape semantics, reproducibility, and accidental repeated draws.
- [Graph compilation and profiling](references/compilation.md): graph/state
  inspection, transformations, modes, real failures, and evidence-led fixes.
- [Custom Ops and differentiation](references/custom-ops.md): type/shape
  contracts, forward/reverse differentiation, numerical derivative checks, and
  supported lowering interfaces.
- [Optional backend lowering](references/custom-backends.md): native JAX,
  PyTorch, and MLX representation, differentiation, and device restrictions.

Read only the references needed for the calculation. This skill is independently
installable; no other skill, host adapter, or service is required. If the graph
belongs to a probabilistic model, numerical correctness does not replace its
formulation, prior checks, inference diagnostics, or predictive criticism.

## Verify the calculation

- Compare compiled values to the declared reference over representative inputs,
  including relevant boundaries. Check shape and dtype as well as values.
- For differentiable computations, check the required Jacobian/vector products
  or gradients independently. Explain nondifferentiable inputs and boundaries;
  never return fabricated zero gradients merely to make inference run.
- For stateful computations, demonstrate both intended progression and
  reproducibility under a reconstructed initial state. Do not assume identical
  random numbers across different backend implementations.
- Reproduce a compiler failure before fixing it. Correct the graph, input
  contract, or supported implementation rather than hiding the exception.
- Separate compilation cost from repeated execution when profiling. Preserve
  existing compiler caches and report measurements rather than universal speed
  claims.
- Record the exact modes/backends exercised. Missing optional dependencies,
  unsupported operations, and untested hardware are different states. Linux
  execution does not establish macOS or accelerator support.
- For custom Ops in PyMC sampling, use `nuts_sampler="nutpie"` only with a
  registered nopython Numba or JAX lowering (not PyTensor's GIL-bound
  `numba.objmode` fallback). For graphs containing a Python/SciPy `perform` Op
  without native lowering, sample with `nuts_sampler="pymc"` and
  `compile_kwargs={"mode": Mode(linker="py", optimizer="fast_run")}`
  (`from pytensor.compile.mode import Mode`) unless `cvm` (`backend="c"`) is
  measured faster with a warm C toolchain—do not force `linker="py"` on pure
  symbolic PyTensor graphs or predictive evaluation. Define custom `Op` classes
  at module top level with immutable `__props__` when using parallel chains
  (`cores > 1`).

### Minimal runnable graph

This float64 vector example compiles a squared norm and its gradient, checks
both against independent references, and exercises the rank contract.

```python
import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.gradient import grad

x = pt.vector("x", dtype="float64")
energy = pt.sqr(x).sum()
evaluate = pytensor.function([x], [energy, grad(energy, x)])

values = np.array([1.0, -2.0, 3.0], dtype="float64")
value, derivative = evaluate(values)
np.testing.assert_allclose(value, np.square(values).sum(), rtol=1e-12)
np.testing.assert_allclose(derivative, 2 * values, rtol=1e-12)
print("Squared norm:", float(value))  # 14.0
print("Gradient:", derivative)  # [ 2. -4.  6.]

try:
    evaluate(values.reshape(1, -1))
except TypeError as error:
    print("Rank-two input rejected:", error)
else:
    raise AssertionError("A vector input accepted a rank-two array")
```

## Optional implementation examples

Prefer built-in operations for ordinary models. The reusable
[BinomialLogpOp](scripts/binomial_logp_op.py) illustrates a pointwise likelihood
with explicit shape, support, and derivative contracts; it requires PyTensor,
NumPy, and SciPy. Keep the modules in this skill's `scripts/` directory together
on the Python import path when using an example.

Import only the lowering needed **before** compiling for that backend:

- [Numba](scripts/binomial_logp_numba.py) requires Numba.
- [JAX](scripts/binomial_logp_jax.py) requires JAX/jaxlib with x64 enabled.
- [PyTorch](scripts/binomial_logp_pytorch.py) requires PyTorch; this example is CPU-only.
- [MLX](scripts/binomial_logp_mlx.py) requires MLX with CPU float64 support.

These dependencies are optional and needed only for the corresponding examples.
Importing the base Op does not register optional lowerings. Check values,
derivatives, state, and unsupported inputs on the actual backend before using
an extension in a model; a working forward calculation does not establish
support for every shape-only, derivative, or accelerator graph.
