```@meta
CurrentModule = NLPModelsExtensions
```

# NLPModelsExtensions.jl

Extension package for [NLPModels.jl](https://github.com/JuliaSmoothOptimizers/NLPModels.jl).
It defines one root type, [`AbstractExtNLPModel`](@ref), for a batch of `nbatch` NLPs with parameters θ:

```math
\begin{aligned}
  \min_{x} \quad & f_k(x, θ_k) \\
  & c^ℓ_k(θ_k) \leq c_k(x, θ_k) \leq c^u_k(θ_k) \\
  & x^ℓ_k(θ_k) \leq x \leq x^u_k(θ_k),
\end{aligned}
\qquad k = 1, …, \texttt{nbatch}.
```

The instances share `nvar`, `ncon`, the sparsity patterns of the Jacobian and of the Hessian of the
Lagrangian, and the bound pattern (see [`check_bound_pattern`](@ref)). Only the numerical data and the
bound values differ. Data are matrices with one column per instance, and the last array dimension is
always the instance.

Every model is batched and parametric. The parameters are an `npar × nbatch` matrix, one column ``θ_k``
per instance, with `npar = 0` by default. An ordinary NLP is `nbatch = 1` and `npar = 0`.

`AbstractExtNLPModel` is not a subtype of `NLPModels.AbstractNLPModel`, so code typed on
`AbstractNLPModel` does not accept it.

## Model layout

A concrete subtype of `AbstractExtNLPModel{T, M}`, with `M <: AbstractMatrix{T}`, holds three fields:

```
AbstractExtNLPModel{T, M}
├── meta::ExtNLPModelMeta{T, M}       the fields of NLPModelMeta and nbatch, data nvar × nbatch, ncon × nbatch
├── par_meta::ParametricNLPModelMeta  npar and the nonzero counts of the derivatives in θ
└── counters::Counters                evaluation counts, one count per batch call
```

This follows `NLPModels`, where an `AbstractNLSModel` holds `nls_meta` next to `meta`.

| Field | Constructor | Getters |
|---|---|---|
| `meta` | [`ExtNLPModelMeta`](@ref) | `get_nvar`, `get_ncon`, `get_x0`, `get_lvar`, …, and [`get_nbatch`](@ref) |
| `par_meta` | [`ParametricNLPModelMeta`](@ref) | [`get_npar`](@ref), [`get_nnzo_par`](@ref), …, and [`par_meta`](@ref) |
| `counters` | `Counters` | `neval_obj`, `neval_jprod`, …, `sum_counters`, `reset!` |

The `NLPModels` getters work on the model and on its meta, and they return matrices for the data.
Getters are the API, so code that uses a model calls them instead of reading the fields.

## Ordinary NLPs

[`ExtNLPModel`](@ref) wraps an ordinary `AbstractNLPModel` as an `AbstractExtNLPModel` with
`nbatch = 1`. Its data are one-column views of the data of the wrapped model, so writes reach the wrapped
model. Evaluations are forwarded to the wrapped model, and the two share one `Counters`.

```julia
ext = ExtNLPModel(nlp)                                              # npar = 0
ext = ExtNLPModel(nlp; par_meta = ParametricNLPModelMeta(; npar = 3))
```

The package that defines the type of `nlp` passes its `par_meta` and extends the [par API](@ref "Par API")
on `ExtNLPModel{T, M, <:ModelType}`.

## Example

A batch of three unconstrained problems ``\min_x \|x - a_k\|^2`` with `nvar = 2`:

```julia
using NLPModels, NLPModelsExtensions

struct Shifted{T} <: AbstractExtNLPModel{T, Matrix{T}}
    meta::ExtNLPModelMeta{T, Matrix{T}}
    par_meta::ParametricNLPModelMeta
    counters::Counters
    A::Matrix{T}
end
Shifted(A::Matrix) = Shifted(ExtNLPModelMeta(size(A, 2), size(A, 1)), ParametricNLPModelMeta(), Counters(), A)

function NLPModels.obj!(nlp::Shifted, X::AbstractMatrix, f::AbstractVector)
    increment!(nlp, :neval_obj)
    f .= vec(sum(abs2, X .- nlp.A; dims = 1))
    return f
end
function NLPModels.grad!(nlp::Shifted, X::AbstractMatrix, G::AbstractMatrix)
    increment!(nlp, :neval_grad)
    G .= 2 .* (X .- nlp.A)
    return G
end

nlp = Shifted([1.0 2.0 3.0; 0.0 0.0 1.0])
X = zeros(2, 3)
obj(nlp, X)       # [1.0, 4.0, 10.0]
grad(nlp, X)      # [-2.0 -4.0 -6.0; 0.0 0.0 -2.0]
get_par(nlp)      # 0 × 3 matrix, npar = 0
cons(nlp, X)      # ERROR: Trying to evaluate constraints, but the problem is unconstrained.
grad_par(nlp, X)  # ERROR: Trying to evaluate derivatives with respect to the parameters, but the problem does not have any.
```

`obj!` and `get_nbatch` are functions of `NLPModels` (≥ 0.21.12), so the example loads both packages.

## Contents

- [API](@ref): evaluation in ``x``, sizes, directions, and how to implement a model.
- [Par API](@ref): the parameters θ and the derivatives in θ, including the bounds.
- [Reference](@ref): all docstrings.
