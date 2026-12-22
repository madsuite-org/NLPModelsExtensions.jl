export ExtNLPModel

"""
    ExtNLPModel(model; par_meta = ParametricNLPModelMeta())

Wrap an ordinary `AbstractNLPModel` as an [`AbstractExtNLPModel`](@ref) with `nbatch = 1`. The data
are one-column views of the data of `model`, so writes reach `model`. Evaluations are forwarded to
`model` on the first column, and the counters are those of `model`. An `AbstractNLSModel` is not supported.

`npar = 0` by default. The package that defines the type of `model` passes its `par_meta` and extends
the parametric functions on `ExtNLPModel{T, M, <:ModelType}`.
"""
struct ExtNLPModel{T, M <: AbstractMatrix{T}, N <: AbstractNLPModel{T}} <: AbstractExtNLPModel{T, M}
    meta::ExtNLPModelMeta{T, M}
    par_meta::ParametricNLPModelMeta
    counters::Counters
    model::N
    σ::Vector{T}
end

function ExtNLPModel(model::AbstractNLPModel{T}; par_meta::ParametricNLPModelMeta = ParametricNLPModelMeta()) where {T}
    col(v) = reshape(v, :, 1)
    meta = ExtNLPModelMeta(
        1, get_nvar(model);
        x0 = col(get_x0(model)), lvar = col(get_lvar(model)), uvar = col(get_uvar(model)),
        nlvb = get_nlvb(model), nlvo = get_nlvo(model), nlvc = get_nlvc(model),
        ncon = get_ncon(model), y0 = col(get_y0(model)), lcon = col(get_lcon(model)), ucon = col(get_ucon(model)),
        nnzo = get_nnzo(model), nnzj = get_nnzj(model), lin_nnzj = get_lin_nnzj(model), nln_nnzj = get_nln_nnzj(model),
        nnzh = get_nnzh(model), lin = get_lin(model), minimize = get_minimize(model), islp = get_islp(model), name = get_name(model),
        variable_bounds_analysis = get_variable_bounds_analysis(model), constraint_bounds_analysis = get_constraint_bounds_analysis(model),
        sparse_jacobian = get_sparse_jacobian(model), sparse_hessian = get_sparse_hessian(model),
        grad_available = get_grad_available(model), jac_available = get_jac_available(model), hess_available = get_hess_available(model),
        jprod_available = get_jprod_available(model), jtprod_available = get_jtprod_available(model), hprod_available = get_hprod_available(model),
    )
    # share the counters object, so evaluations counted by `model` show on the wrapper
    return ExtNLPModel(meta, par_meta, NLPModels.get_counters(model), model, zeros(T, 1))
end

# Objective weight for the vector API of `model`. A σ off the host is copied through a one-element host buffer.
_obj_weight(::ExtNLPModel, σ::Array) = σ[1]
_obj_weight(nlp::ExtNLPModel, σ::AbstractVector) = (copyto!(nlp.σ, 1, σ, 1, 1); nlp.σ[1])

# Apply `f!(v, av)` to each direction of the single instance, counting one call of `counter`.
function _forward_directions!(f!, nlp::ExtNLPModel, counter::Symbol, V::_Directions, AV::_Directions)
    count = getproperty(nlp.counters, counter)
    one_call = deepcopy(nlp.counters)
    V3, AV3 = _as_directions(V), _as_directions(AV)
    for j in axes(V3, 2)
        f!(view(V3, :, j, 1), view(AV3, :, j, 1))
        j == 1 && _copy_counters!(one_call, nlp.counters)
    end
    _copy_counters!(nlp.counters, one_call)
    setproperty!(nlp.counters, counter, count + 1)
    return AV
end

function _copy_counters!(dest::Counters, src::Counters)
    for counter in fieldnames(Counters)
        setproperty!(dest, counter, getproperty(src, counter))
    end
    return dest
end

NLPModels.sum_counters(nlp::ExtNLPModel) = NLPModels.sum_counters(nlp.model)

function NLPModels.reset!(nlp::ExtNLPModel)
    NLPModels.reset!(nlp.model)
    return nlp
end

function NLPModels.reset_data!(nlp::ExtNLPModel)
    NLPModels.reset_data!(nlp.model)
    return nlp
end

function obj!(nlp::ExtNLPModel, X::AbstractMatrix, f::AbstractVector)
    @sizecheck get_nvar(nlp) 1 X
    @lencheck 1 f
    return fill!(f, obj(nlp.model, view(X, :, 1)))
end

function grad!(nlp::ExtNLPModel, X::AbstractMatrix, G::AbstractMatrix)
    @sizecheck get_nvar(nlp) 1 X G
    grad!(nlp.model, view(X, :, 1), view(G, :, 1))
    return G
end

function cons!(nlp::ExtNLPModel, X::AbstractMatrix, C::AbstractMatrix)
    @sizecheck get_nvar(nlp) 1 X
    @sizecheck get_ncon(nlp) 1 C
    cons!(nlp.model, view(X, :, 1), view(C, :, 1))
    return C
end

function jac_structure!(nlp::ExtNLPModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    @lencheck get_nnzj(nlp) rows cols
    return jac_structure!(nlp.model, rows, cols)
end

function jac_coord!(nlp::ExtNLPModel, X::AbstractMatrix, V::AbstractMatrix)
    @sizecheck get_nvar(nlp) 1 X
    @sizecheck get_nnzj(nlp) 1 V
    jac_coord!(nlp.model, view(X, :, 1), view(V, :, 1))
    return V
end

function hess_structure!(nlp::ExtNLPModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    @lencheck get_nnzh(nlp) rows cols
    return hess_structure!(nlp.model, rows, cols)
end

function hess_coord!(nlp::ExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector, V::AbstractMatrix)
    _check_hess_args(nlp, X, Y, σ)
    @sizecheck get_nnzh(nlp) 1 V
    hess_coord!(nlp.model, view(X, :, 1), view(Y, :, 1), view(V, :, 1); obj_weight = _obj_weight(nlp, σ))
    return V
end

function jprod!(nlp::ExtNLPModel, X::AbstractMatrix, V::_Directions, JV::_Directions)
    check_constrained(nlp)
    @sizecheck get_nvar(nlp) 1 X
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, JV, get_ncon(nlp), "JV")
    get_ncon(nlp) == 0 && return (increment!(nlp, :neval_jprod); JV)
    x = view(X, :, 1)
    return _forward_directions!((v, jv) -> jprod!(nlp.model, x, v, jv), nlp, :neval_jprod, V, JV)
end

function jtprod!(nlp::ExtNLPModel, X::AbstractMatrix, V::_Directions, JtV::_Directions)
    check_constrained(nlp)
    @sizecheck get_nvar(nlp) 1 X
    _check_directions(nlp, V, get_ncon(nlp))
    _check_product(V, JtV, get_nvar(nlp), "JtV")
    get_ncon(nlp) == 0 && return (increment!(nlp, :neval_jtprod); fill!(JtV, zero(eltype(JtV))))
    x = view(X, :, 1)
    return _forward_directions!((v, jtv) -> jtprod!(nlp.model, x, v, jtv), nlp, :neval_jtprod, V, JtV)
end

function hprod!(
        nlp::ExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, V::_Directions, σ::AbstractVector, HV::_Directions,
    )
    _check_hess_args(nlp, X, Y, σ)
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, HV, get_nvar(nlp), "HV")
    x, y, obj_weight = view(X, :, 1), view(Y, :, 1), _obj_weight(nlp, σ)
    return _forward_directions!((v, hv) -> hprod!(nlp.model, x, y, v, hv; obj_weight), nlp, :neval_hprod, V, HV)
end
