"""
    NLPModelsExtensions

Extensions of the `NLPModels` API on one root, [`AbstractExtNLPModel`](@ref): a batch of `nbatch` NLPs
with parameters θ (`npar × nbatch`), sharing one sparsity and bound pattern. An ordinary NLP is
`nbatch = 1` and `npar = 0`, wrapped with [`ExtNLPModel`](@ref). `AbstractExtNLPModel` is not an `AbstractNLPModel`.
"""
module NLPModelsExtensions

using NLPModels
import NLPModels: obj, obj!, grad, grad!, cons, cons!, jac_coord, jac_coord!, jac_structure, jac_structure!,
    hess_coord, hess_coord!, hess_structure, hess_structure!, jprod, jprod!, jtprod, jtprod!, hprod, hprod!, get_nbatch,
    has_bounds, bound_constrained, unconstrained, linearly_constrained, equality_constrained, inequality_constrained,
    has_equalities, has_inequalities

const LAGRANGIAN_HESSIAN_PAR = raw"""
```math
∂²L/∂x∂θ(x,y) = σ ∂²f/∂x∂θ(x) + \sum_i yᵢ ∂²cᵢ/∂x∂θ(x),
```
with `σ` the objective weight of the instance"""

export AbstractExtNLPModel

"""
    AbstractExtNLPModel{T, M <: AbstractMatrix{T}}

A batch of `nbatch` NLPs that share dimensions, the sparsity patterns of the Jacobian and the
Hessian of the Lagrangian, and the bound pattern. Only the numerical data and the bound values differ. Data are matrices of
type `M` with one column per instance, and `get_nvar`, `get_ncon`, `get_nnzj` and `get_nnzh`
are per instance. Each instance has parameters θ, a column of the `npar × nbatch` matrix [`get_par`](@ref).
An ordinary NLP is `nbatch = 1` and `npar = 0`. It is not an `AbstractNLPModel`.

Concrete models store a [`ExtNLPModelMeta`](@ref) in `nlp.meta`, a [`ParametricNLPModelMeta`](@ref) in
`nlp.par_meta` and a `Counters` in `nlp.counters`, as `NLPModels` does with `nls_meta`.
"""
abstract type AbstractExtNLPModel{T, M <: AbstractMatrix{T}} end

include("utils.jl")
include("par_meta.jl")
include("meta.jl")
include("tools.jl")
include("counters.jl")
include("show.jl")
include("api.jl")
include("par_api.jl")
include("par_bounds.jl")
include("ext_nlp_model.jl")

end
