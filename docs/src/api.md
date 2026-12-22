```@meta
CurrentModule = NLPModelsExtensions
```

# API

The API evaluates each instance and its derivatives in ``x``. It is the batched form of the `NLPModels`
API: the functions have the same names and take matrices with one column per instance.
For instance ``k`` with objective weight ``σ_k`` and multipliers ``y``, the Lagrangian is

```math
L_k(x, y; σ_k) = σ_k f_k(x) + y^T c_k(x).
```

## Sizes

| Argument or result | Size |
|---|---|
| `X`, points | `nvar × nbatch` |
| `Y`, multipliers | `ncon × nbatch` |
| `σ`, objective weights | `nbatch` |
| `f`, objective values | `nbatch` |
| `G`, gradients | `nvar × nbatch` |
| `C`, constraint values | `ncon × nbatch` |
| `rows`, `cols` of the Jacobian | `nnzj`, shared by the instances |
| `vals`, Jacobian values | `nnzj × nbatch` |
| `rows`, `cols` of the Hessian | `nnzh`, shared by the instances, lower triangle |
| `vals`, Hessian values | `nnzh × nbatch` |

`nvar`, `ncon`, `nnzj` and `nnzh` are per instance. Sizes are checked on entry, before allocating or
evaluating, and a wrong size throws a `DimensionError`. Array arguments are typed by dimension, so a
vector where a matrix is expected throws a `MethodError`.

Allocating functions allocate with `similar(get_x0(nlp), ...)`, so results have the storage type of the model.
Array arguments live on the same device as the model's arrays. This includes the vectors `σ` and `f`: `σ` is not a
scalar as in `NLPModels`, so a GPU model takes a GPU vector, and [`obj`](@ref) returns one. The device is not checked.
The allocating structure functions [`jac_structure`](@ref) and [`hess_structure`](@ref) return host `Vector{Int}`.

## Directions

Products take directions `V` of size `n × nbatch`, one direction per instance, or `n × d × nbatch`,
`d` directions per instance. A 2-D `V` is the case `d = 1`. The product has the same layout as `V`.

| Function | `V` | Product |
|---|---|---|
| [`jprod`](@ref) | `nvar × nbatch` or `nvar × d × nbatch` | `ncon × nbatch` or `ncon × d × nbatch` |
| [`jtprod`](@ref) | `ncon × nbatch` or `ncon × d × nbatch` | `nvar × nbatch` or `nvar × d × nbatch` |
| [`hprod`](@ref) | `nvar × nbatch` or `nvar × d × nbatch` | `nvar × nbatch` or `nvar × d × nbatch` |

## Reference guide

The naming follows `NLPModels`:

- `!` means in place
- `_coord` means sparse coordinate format, with values of size `nnz × nbatch` for a structure shared by the instances
- `prod` means matrix-vector product, `tprod` the transposed product

| Function | Functions |
|---|---|
| ``f(x)`` | [`obj`](@ref), [`obj!`](@ref) |
| ``\nabla f(x)`` | [`grad`](@ref), [`grad!`](@ref) |
| ``c(x)`` | [`cons`](@ref), [`cons!`](@ref) |
| ``J(x)`` | [`jac_structure`](@ref), [`jac_structure!`](@ref), [`jac_coord`](@ref), [`jac_coord!`](@ref), [`jprod`](@ref), [`jprod!`](@ref), [`jtprod`](@ref), [`jtprod!`](@ref) |
| ``σ \nabla^2 f(x)`` | [`hess_structure`](@ref), [`hess_structure!`](@ref), [`hess_coord`](@ref), [`hess_coord!`](@ref), [`hprod`](@ref), [`hprod!`](@ref) |
| ``\nabla^2 L(x, y; σ)`` | [`hess_structure`](@ref), [`hess_structure!`](@ref), [`hess_coord`](@ref), [`hess_coord!`](@ref), [`hprod`](@ref), [`hprod!`](@ref) |

The objective Hessian functions are the Lagrangian Hessian functions without `Y`, evaluated with `Y = 0`.
The functions that a model implements are listed in [Implementing a model](@ref).

## Unconstrained problems

As in `NLPModels`, the constraint functions throw when the problem is unconstrained, that is
`ncon = 0` and no finite variable bounds:

```
Trying to evaluate constraints, but the problem is unconstrained.
```

The functions that check are [`cons`](@ref), [`jac_structure`](@ref), [`jac_coord`](@ref), [`jprod`](@ref),
[`jprod!`](@ref), [`jtprod`](@ref), [`jtprod!`](@ref), and the Lagrangian forms `hess_coord(nlp, X, Y, σ)`
and `hprod(nlp, X, Y, V, σ)`. A bound-constrained problem has `ncon = 0` and evaluates them with empty results.

The query functions take the model or its meta, as in `NLPModels`:
[`has_bounds`](@ref), [`bound_constrained`](@ref), [`unconstrained`](@ref), [`linearly_constrained`](@ref),
[`equality_constrained`](@ref), [`inequality_constrained`](@ref), [`has_equalities`](@ref), [`has_inequalities`](@ref).

A solver calls [`check_supported`](@ref) first, with the features it supports. It throws if the problem has another
feature that changes the solution. No such feature exists yet, and θ is not one of them.

## Counters

Counters count batch calls: one evaluation of all instances is one count. The model evaluation
methods increment their own counters, as `NLPModels` implementers do. The default products increment
`neval_jprod`, `neval_jtprod` and `neval_hprod` once per call, for any `d`. `neval_obj`, `sum_counters`,
`reset!` and the other counter functions of `NLPModels` work on the model. The par API does not increment counters.

## Implementing a model

A model is a subtype of [`AbstractExtNLPModel`](@ref) with the fields `meta`, `par_meta` and `counters`.
It implements the in-place methods below. The structure is shared by the instances, and the values have one
column per instance.

| Method | Sizes |
|---|---|
| `obj!(nlp, X, f)` | `f`: `nbatch` |
| `grad!(nlp, X, G)` | `G`: `nvar × nbatch` |
| `cons!(nlp, X, C)` | `C`: `ncon × nbatch` |
| `jac_structure!(nlp, rows, cols)` | length `nnzj` |
| `jac_coord!(nlp, X, vals)` | `vals`: `nnzj × nbatch` |
| `hess_structure!(nlp, rows, cols)` | length `nnzh` |
| `hess_coord!(nlp, X, Y, σ, vals)` | `Y`: `ncon × nbatch`, `σ`: `nbatch`, `vals`: `nnzh × nbatch` |

These are the functions of `NLPModels` (≥ 0.21.12), so a model extends `NLPModels.obj!`, `NLPModels.grad!`
and the others. The allocating functions, the objective Hessian functions and the products follow from them.

- Type the arguments as the defaults do: `X::AbstractMatrix`, `f::AbstractVector`, `σ::AbstractVector`, and
  `rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}` for the structure. Other signatures are
  ambiguous with the defaults.
- The default products build the matrices from the structure and the values, and multiply on the CPU with
  `coo_prod!` and `coo_sym_prod!`. A model with its own kernels, for example on the GPU, overrides
  `jprod!(nlp, X, V, JV)`, `jtprod!(nlp, X, V, JtV)` and `hprod!(nlp, X, Y, V, σ, HV)`.
- The bound pattern must be shared by the instances: each variable and constraint is in the same bound
  partitions of `NLPModelMeta` in every instance. [`ExtNLPModelMeta`](@ref) calls [`check_bound_pattern`](@ref)
  and throws an `ArgumentError` otherwise, so `get_ifix`, `get_jfix` and the other partitions are shared by the batch.

The model below has ``f_k(x) = (x_1 - θ_{1k})^2 + x_2^2`` and ``c(x) = x_1 x_2 \geq θ_{2k}``. Its data
`Θ` are the parameters of the instances, declared in `par_meta` and used on the [Par API](@ref) page.

```julia
using NLPModels, NLPModelsExtensions

struct ExampleModel{T} <: AbstractExtNLPModel{T, Matrix{T}}
    meta::ExtNLPModelMeta{T, Matrix{T}}
    par_meta::ParametricNLPModelMeta
    counters::Counters
    Θ::Matrix{T}
end

function ExampleModel(Θ::Matrix)
    nbatch = size(Θ, 2)
    meta = ExtNLPModelMeta(nbatch, 2; ncon = 1, lcon = Θ[2:2, :], nnzj = 2, nnzh = 3)
    par_meta = ParametricNLPModelMeta(; npar = 2, nnzo_par = 1, nnzh_par = 1, nnzj_lcon_par = 1)
    return ExampleModel(meta, par_meta, Counters(), copy(Θ))
end

function NLPModels.obj!(nlp::ExampleModel, X::AbstractMatrix, f::AbstractVector)
    increment!(nlp, :neval_obj)
    f .= (X[1, :] .- nlp.Θ[1, :]) .^ 2 .+ X[2, :] .^ 2
    return f
end
function NLPModels.grad!(nlp::ExampleModel, X::AbstractMatrix, G::AbstractMatrix)
    increment!(nlp, :neval_grad)
    G[1, :] .= 2 .* (X[1, :] .- nlp.Θ[1, :])
    G[2, :] .= 2 .* X[2, :]
    return G
end
function NLPModels.cons!(nlp::ExampleModel, X::AbstractMatrix, C::AbstractMatrix)
    increment!(nlp, :neval_cons)
    C[1, :] .= X[1, :] .* X[2, :]
    return C
end
function NLPModels.jac_structure!(nlp::ExampleModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    copyto!(rows, [1, 1])
    copyto!(cols, [1, 2])
    return rows, cols
end
function NLPModels.jac_coord!(nlp::ExampleModel, X::AbstractMatrix, vals::AbstractMatrix)
    increment!(nlp, :neval_jac)
    vals[1, :] .= X[2, :]
    vals[2, :] .= X[1, :]
    return vals
end
function NLPModels.hess_structure!(nlp::ExampleModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    copyto!(rows, [1, 2, 2])
    copyto!(cols, [1, 1, 2])
    return rows, cols
end
function NLPModels.hess_coord!(
        nlp::ExampleModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector, vals::AbstractMatrix,
    )
    increment!(nlp, :neval_hess)
    vals[1, :] .= 2 .* σ
    vals[2, :] .= Y[1, :]
    vals[3, :] .= 2 .* σ
    return vals
end

nlp = ExampleModel([1.0 2.0 3.0; 0.5 1.0 1.5])
X = [1.0 2.0 3.0; 1.0 1.0 1.0]
Y = [1.0 2.0 3.0]
σ = [1.0, 1.0, 0.5]

obj(nlp, X)                 # [1.0, 1.0, 1.0]
cons(nlp, X)                # [1.0 2.0 3.0]
jac_coord(nlp, X)           # [1.0 1.0 1.0; 1.0 2.0 3.0]
hess_coord(nlp, X, Y, σ)    # [2.0 2.0 1.0; 1.0 2.0 3.0; 2.0 2.0 1.0]

V = [1.0 0.0 1.0; 0.0 1.0 1.0]
jprod(nlp, X, V)            # [1.0 2.0 4.0]
hprod(nlp, X, Y, V, σ)      # [2.0 2.0 4.0; 1.0 2.0 4.0]
jprod(nlp, X, rand(2, 4, 3))  # 1 × 4 × 3, four directions per instance
obj(nlp, zeros(2, 2))       # ERROR: DimensionError: Input X size 2 should have length 3 not 2
```
