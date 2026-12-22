"""
    NLPModelsExtensions

Extensions of the `NLPModels` API on one root, [`AbstractExtNLPModel`](@ref): a batch of `nbatch` NLPs
with parameters θ (`npar × nbatch`), sharing one sparsity and bound pattern. An ordinary NLP is
`nbatch = 1` and `npar = 0`. `AbstractExtNLPModel` is not an `AbstractNLPModel`.
"""
module NLPModelsExtensions

using NLPModels
import NLPModels: obj, obj!, grad, grad!, cons, cons!, jac_coord, jac_coord!, jac_structure, jac_structure!,
    hess_coord, hess_coord!, hess_structure, hess_structure!, jprod, jprod!, jtprod, jtprod!, hprod, hprod!, get_nbatch,
    has_bounds, bound_constrained, unconstrained, linearly_constrained, equality_constrained, inequality_constrained,
    has_equalities, has_inequalities

export AbstractExtNLPModel

"""
    AbstractExtNLPModel{T, M <: AbstractMatrix{T}}

Base type for a batch of `nbatch` NLPs with parameters θ. An ordinary NLP is `nbatch = 1` and `npar = 0`.

The instances share the dimensions, sparsity patterns and bound pattern.
Data are matrices of type `M` with one column per instance.
Concrete models have the fields `meta` ([`ExtNLPModelMeta`](@ref)), `par_meta` ([`ParametricNLPModelMeta`](@ref)) and `counters`.
"""
abstract type AbstractExtNLPModel{T, M <: AbstractMatrix{T}} end

include("utils.jl")
include("meta.jl")
include("tools.jl")
include("counters.jl")
include("show.jl")
include("api.jl")

include("ParametricNLPModels/par_meta.jl")
include("ParametricNLPModels/par_api.jl")

end
