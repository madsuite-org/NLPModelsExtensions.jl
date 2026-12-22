```@meta
CurrentModule = NLPModelsExtensions
```

# Par API

Each instance ``k`` has parameters ``θ_k``, a column of the `npar × nbatch` matrix returned by [`get_par`](@ref).
The par API evaluates the derivatives of each instance in θ:

- ``∂f/∂θ``, the objective gradient in θ, `npar` per instance
- ``∂c/∂θ``, the constraints Jacobian in θ, `ncon × npar` per instance
- ``∂²L/∂x∂θ``, the Lagrangian Hessian in ``x`` and θ, `nvar × npar` per instance
- ``∂x^ℓ/∂θ``, ``∂x^u/∂θ``, ``∂c^ℓ/∂θ``, ``∂c^u/∂θ``, the bounds in θ, `nvar × npar` and `ncon × npar` per instance

with

```math
∂²L/∂x∂θ(x, y) = σ ∂²f/∂x∂θ(x) + \sum_i y_i ∂²c_i/∂x∂θ(x).
```

``∂²L/∂x∂θ`` is not symmetric, so its structure holds all nonzeros, with rows in ``x`` and columns in θ.
The bound Jacobians do not depend on ``x``, so their functions take no `X`.

## Par meta

The dimensions and nonzero counts are in the [`ParametricNLPModelMeta`](@ref) of the model, returned by
[`par_meta`](@ref). Counts are per instance, since the sparsity patterns are shared by the instances.

| Block | Count | Coordinate values |
|---|---|---|
| θ | [`get_npar`](@ref) | `npar × nbatch` (dense) |
| ``∂f/∂θ`` | [`get_nnzo_par`](@ref) | `npar × nbatch` (dense) |
| ``∂c/∂θ`` | [`get_nnzj_par`](@ref) | `nnzj_par × nbatch` |
| ``∂²L/∂x∂θ`` | [`get_nnzh_par`](@ref) | `nnzh_par × nbatch` |
| ``∂x^ℓ/∂θ`` | [`get_nnzj_lvar_par`](@ref) | `nnzj_lvar_par × nbatch` |
| ``∂x^u/∂θ`` | [`get_nnzj_uvar_par`](@ref) | `nnzj_uvar_par × nbatch` |
| ``∂c^ℓ/∂θ`` | [`get_nnzj_lcon_par`](@ref) | `nnzj_lcon_par × nbatch` |
| ``∂c^u/∂θ`` | [`get_nnzj_ucon_par`](@ref) | `nnzj_ucon_par × nbatch` |

## Reference guide

The naming follows the [API](@ref):

- `_par` means in θ
- `lvar_`, `uvar_`, `lcon_`, `ucon_` name the bound
- `htprod` is the transposed product of ``∂²L/∂x∂θ``

| Function | Functions |
|---|---|
| ``θ`` | [`get_par`](@ref), [`set_par!`](@ref) |
| ``∂f/∂θ`` | [`grad_par`](@ref), [`grad_par!`](@ref) |
| ``∂c/∂θ`` | [`jac_par_structure`](@ref), [`jac_par_structure!`](@ref), [`jac_par_coord`](@ref), [`jac_par_coord!`](@ref), [`jprod_par`](@ref), [`jprod_par!`](@ref), [`jtprod_par`](@ref), [`jtprod_par!`](@ref) |
| ``∂²L/∂x∂θ`` | [`hess_par_structure`](@ref), [`hess_par_structure!`](@ref), [`hess_par_coord`](@ref), [`hess_par_coord!`](@ref), [`hprod_par`](@ref), [`hprod_par!`](@ref), [`htprod_par`](@ref), [`htprod_par!`](@ref) |
| ``∂x^ℓ/∂θ`` | [`lvar_jac_par_structure`](@ref), [`lvar_jac_par_structure!`](@ref), [`lvar_jac_par_coord`](@ref), [`lvar_jac_par_coord!`](@ref), [`lvar_jprod_par`](@ref), [`lvar_jprod_par!`](@ref), [`lvar_jtprod_par`](@ref), [`lvar_jtprod_par!`](@ref) |
| ``∂x^u/∂θ`` | [`uvar_jac_par_structure`](@ref), [`uvar_jac_par_structure!`](@ref), [`uvar_jac_par_coord`](@ref), [`uvar_jac_par_coord!`](@ref), [`uvar_jprod_par`](@ref), [`uvar_jprod_par!`](@ref), [`uvar_jtprod_par`](@ref), [`uvar_jtprod_par!`](@ref) |
| ``∂c^ℓ/∂θ`` | [`lcon_jac_par_structure`](@ref), [`lcon_jac_par_structure!`](@ref), [`lcon_jac_par_coord`](@ref), [`lcon_jac_par_coord!`](@ref), [`lcon_jprod_par`](@ref), [`lcon_jprod_par!`](@ref), [`lcon_jtprod_par`](@ref), [`lcon_jtprod_par!`](@ref) |
| ``∂c^u/∂θ`` | [`ucon_jac_par_structure`](@ref), [`ucon_jac_par_structure!`](@ref), [`ucon_jac_par_coord`](@ref), [`ucon_jac_par_coord!`](@ref), [`ucon_jprod_par`](@ref), [`ucon_jprod_par!`](@ref), [`ucon_jtprod_par`](@ref), [`ucon_jtprod_par!`](@ref) |

Products take directions as in the [API](@ref), `n × nbatch` or `n × d × nbatch`:

| Function | `V` rows | Product rows |
|---|---|---|
| [`jprod_par`](@ref) | `npar` | `ncon` |
| [`jtprod_par`](@ref) | `ncon` | `npar` |
| [`hprod_par`](@ref) | `npar` | `nvar` |
| [`htprod_par`](@ref) | `nvar` | `npar` |
| `lvar_jprod_par`, `uvar_jprod_par` | `npar` | `nvar` |
| `lvar_jtprod_par`, `uvar_jtprod_par` | `nvar` | `npar` |
| `lcon_jprod_par`, `ucon_jprod_par` | `npar` | `ncon` |
| `lcon_jtprod_par`, `ucon_jtprod_par` | `ncon` | `npar` |

## Defaults

- With `npar = 0`, the default, every par API function throws, as the constraint functions do for an unconstrained problem:
  ```
  Trying to evaluate derivatives with respect to the parameters, but the problem does not have any.
  ```
  The exceptions are [`get_par`](@ref), which returns a `0 × nbatch` matrix, and [`set_par!`](@ref),
  which accepts a `0 × nbatch` matrix and does nothing.
- With `npar > 0`, a block whose count is zero needs no method. Its structure is empty, its products are
  zero, and [`grad_par`](@ref) returns zeros when `nnzo_par = 0`.
- With `npar > 0`, a block whose count is nonzero must be implemented, as must `get_par` and `set_par!`.
  The default throws `"<type> does not implement <function>"`.
- A model that does not implement ``∂f/∂θ``, ``∂c/∂θ`` or ``∂²L/∂x∂θ`` sets `grad_par_available`, `jac_par_available` or
  `hess_par_available` to `false`. The default then throws the same error, also when the count is zero.

## Implementing the par API

A model implements, for each block with a nonzero count, the in-place structure and values:

| Method | Sizes |
|---|---|
| `get_par(nlp)` | returns `npar × nbatch` |
| `set_par!(nlp, Θ)` | `Θ`: `npar × nbatch` |
| `grad_par!(nlp, X, G)` | `G`: `npar × nbatch` |
| `jac_par_structure!(nlp, rows, cols)` | length `nnzj_par` |
| `jac_par_coord!(nlp, X, vals)` | `vals`: `nnzj_par × nbatch` |
| `hess_par_structure!(nlp, rows, cols)` | length `nnzh_par` |
| `hess_par_coord!(nlp, X, Y, σ, vals)` | `vals`: `nnzh_par × nbatch` |
| `lvar_jac_par_structure!(nlp, rows, cols)` and the other bounds | length `nnzj_lvar_par` |
| `lvar_jac_par_coord!(nlp, vals)` and the other bounds | `vals`: `nnzj_lvar_par × nbatch` |

These are functions of `NLPModelsExtensions`, so a model extends `NLPModelsExtensions.get_par` and the others.
The products follow from them, on the CPU. A model with its own kernels overrides `jprod_par!(nlp, X, V, JV)`,
`jtprod_par!(nlp, X, V, JtV)`, `hprod_par!(nlp, X, Y, V, σ, HV)` and `htprod_par!(nlp, X, Y, V, σ, HtV)`.

## `set_par!` and the bound pattern

`set_par!` may change bounds, for example when ``c^ℓ`` depends on θ. The model writes the new bounds into its
meta, and it must keep the bound pattern: each variable and constraint stays in the same bound partitions
(`ifix`, `ilow`, `iupp`, `irng`, `ifree`, `iinf` and the `j` partitions). The core does not check this on
`set_par!`. Call [`check_bound_pattern`](@ref) to check it.

## Example

This continues the model of the [API](@ref) page, ``f_k(x) = (x_1 - θ_{1k})^2 + x_2^2`` and
``c(x) = x_1 x_2 \geq θ_{2k}``. Its `par_meta` declares `nnzo_par = 1`, `nnzh_par = 1` and
`nnzj_lcon_par = 1`. ``∂c/∂θ``, ``∂x^ℓ/∂θ``, ``∂x^u/∂θ`` and ``∂c^u/∂θ`` have zero counts and use the defaults.

```julia
NLPModelsExtensions.get_par(nlp::ExampleModel) = nlp.Θ
function NLPModelsExtensions.set_par!(nlp::ExampleModel, Θ::AbstractMatrix)
    copyto!(nlp.Θ, Θ)
    nlp.meta.lcon[1, :] .= Θ[2, :]
    return nlp
end
function NLPModelsExtensions.grad_par!(nlp::ExampleModel, X::AbstractMatrix, G::AbstractMatrix)
    G[1, :] .= -2 .* (X[1, :] .- nlp.Θ[1, :])
    G[2, :] .= 0
    return G
end
function NLPModelsExtensions.hess_par_structure!(nlp::ExampleModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    rows[1], cols[1] = 1, 1
    return rows, cols
end
function NLPModelsExtensions.hess_par_coord!(
        nlp::ExampleModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector, vals::AbstractMatrix,
    )
    vals[1, :] .= -2 .* σ
    return vals
end
function NLPModelsExtensions.lcon_jac_par_structure!(nlp::ExampleModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    rows[1], cols[1] = 1, 2
    return rows, cols
end
NLPModelsExtensions.lcon_jac_par_coord!(nlp::ExampleModel, vals::AbstractMatrix) = fill!(vals, 1)

nlp = ExampleModel([1.0 2.0 3.0; 0.5 1.0 1.5])
X = zeros(2, 3)
Y = [1.0 2.0 3.0]
σ = [1.0, 1.0, 0.5]
V = [1.0 0.0 1.0; 0.0 1.0 1.0]

get_par(nlp)                    # [1.0 2.0 3.0; 0.5 1.0 1.5]
grad_par(nlp, X)                # [2.0 4.0 6.0; 0.0 0.0 0.0]
hess_par_coord(nlp, X, Y, σ)    # [-2.0 -2.0 -1.0]
hprod_par(nlp, X, Y, V, σ)      # [-2.0 0.0 -1.0; 0.0 0.0 0.0]
jprod_par(nlp, X, V)            # [0.0 0.0 0.0], nnzj_par = 0
lcon_jprod_par(nlp, V)          # [0.0 1.0 1.0]

set_par!(nlp, [1.0 2.0 3.0; 0.0 2.0 4.0])
get_lcon(nlp)                   # [0.0 2.0 4.0]
check_bound_pattern(nlp)        # nothing, the pattern is kept
```
