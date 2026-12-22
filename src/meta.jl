export AbstractExtNLPModelMeta, ExtNLPModelMeta, check_bound_pattern

"""
    AbstractExtNLPModelMeta{T, M <: AbstractMatrix{T}}

Base type for metadata related to an [`AbstractExtNLPModel`](@ref).
"""
abstract type AbstractExtNLPModelMeta{T, M <: AbstractMatrix{T}} end

"""
    ExtNLPModelMeta(nbatch, nvar; kwargs...)
    ExtNLPModelMeta(meta::AbstractExtNLPModelMeta; kwargs...)

Metadata of a batch of `nbatch` NLPs with `nvar` variables each. Data are matrices with one
column per instance. The second form copies `meta` with the given fields changed.

- `x0`, `lvar`, `uvar`: initial point and variable bounds, `nvar × nbatch`
- `nlvb`, `nlvo`, `nlvc`: number of nonlinear variables in both the objective and the constraints, in the objective, in the constraints
- `ncon`: number of constraints per instance
- `y0`, `lcon`, `ucon`: initial multipliers and constraint bounds, `ncon × nbatch`
- `nnzo`: nonzeros per instance in the gradient
- `nnzj`, `nnzh`: nonzeros per instance in the Jacobian and in the lower triangle of the Hessian of the Lagrangian
- `lin_nnzj`, `nln_nnzj`: nonzeros per instance in the Jacobian of the linear and of the nonlinear constraints
- `lin`: indices of the linear constraints, shared by the batch
- `minimize`: whether the instances are minimized
- `islp`: whether the instances are linear programs
- `name`: name of the batch
- `variable_bounds_analysis`, `constraint_bounds_analysis`: whether to compute the variable and the constraint bound partitions
- `sparse_jacobian`, `sparse_hessian`: whether the Jacobian and the Hessian of the Lagrangian are sparse
- `grad_available`, `jac_available`, `hess_available`, `jprod_available`, `jtprod_available`, `hprod_available`: whether the function is implemented

Computed, shared by the batch:
- `ifix`, `ilow`, `iupp`, `irng`, `ifree`, `iinf`: variable bound partitions, as in `NLPModelMeta`
- `jfix`, `jlow`, `jupp`, `jrng`, `jfree`, `jinf`: constraint bound partitions, as in `NLPModelMeta`
- `nln`, `nlin`, `nnln`: indices of the nonlinear constraints, number of linear and of nonlinear constraints

`get_nvar`, `get_x0` and the other `NLPModels` getters work on the meta and on the model.
The bound pattern must be shared by the batch, see [`check_bound_pattern`](@ref).
"""
struct ExtNLPModelMeta{T, M <: AbstractMatrix{T}} <: AbstractExtNLPModelMeta{T, M}
    nbatch::Int
    nvar::Int
    x0::M
    lvar::M
    uvar::M
    ifix::Vector{Int}
    ilow::Vector{Int}
    iupp::Vector{Int}
    irng::Vector{Int}
    ifree::Vector{Int}
    iinf::Vector{Int}
    nlvb::Int
    nlvo::Int
    nlvc::Int
    ncon::Int
    y0::M
    lcon::M
    ucon::M
    jfix::Vector{Int}
    jlow::Vector{Int}
    jupp::Vector{Int}
    jrng::Vector{Int}
    jfree::Vector{Int}
    jinf::Vector{Int}
    nnzo::Int
    nnzj::Int
    lin_nnzj::Int
    nln_nnzj::Int
    nnzh::Int
    nlin::Int
    nnln::Int
    lin::Vector{Int}
    nln::Vector{Int}
    minimize::Bool
    islp::Bool
    name::String
    variable_bounds_analysis::Bool
    constraint_bounds_analysis::Bool
    sparse_jacobian::Bool
    sparse_hessian::Bool
    grad_available::Bool
    jac_available::Bool
    hess_available::Bool
    jprod_available::Bool
    jtprod_available::Bool
    hprod_available::Bool
end

function ExtNLPModelMeta(
        nbatch::Int, nvar::Int;
        x0::M = zeros(nvar, nbatch),
        lvar::M = fill!(similar(x0), eltype(x0)(-Inf)),
        uvar::M = fill!(similar(x0), eltype(x0)(Inf)),
        nlvb::Int = nvar,
        nlvo::Int = nvar,
        nlvc::Int = nvar,
        ncon::Int = 0,
        y0::M = fill!(similar(x0, ncon, nbatch), zero(eltype(x0))),
        lcon::M = fill!(similar(y0), eltype(x0)(-Inf)),
        ucon::M = fill!(similar(y0), eltype(x0)(Inf)),
        nnzo::Int = nvar,
        nnzj::Int = nvar * ncon,
        lin_nnzj::Int = 0,
        nln_nnzj::Int = nnzj - lin_nnzj,
        nnzh::Int = nvar * (nvar + 1) ÷ 2,
        lin::AbstractVector{<:Integer} = Int[],
        minimize::Bool = true,
        islp::Bool = false,
        name::String = "Generic",
        variable_bounds_analysis::Bool = true,
        constraint_bounds_analysis::Bool = true,
        sparse_jacobian::Bool = true,
        sparse_hessian::Bool = true,
        grad_available::Bool = true,
        jac_available::Bool = ncon > 0,
        hess_available::Bool = true,
        jprod_available::Bool = ncon > 0,
        jtprod_available::Bool = ncon > 0,
        hprod_available::Bool = true,
    ) where {M <: AbstractMatrix}
    if nbatch < 1 || nvar < 1 || ncon < 0 || nnzj < 0 || nnzh < 0
        error("Nonsensical dimensions")
    end
    @sizecheck nvar nbatch x0 lvar uvar
    @sizecheck ncon nbatch y0 lcon ucon
    @rangecheck 1 ncon lin
    @assert nnzj == lin_nnzj + nln_nnzj
    allunique(lin) || error("lin has repeated indices")
    lin = sort!(collect(Int, lin))
    nln = setdiff(1:ncon, lin)

    var_pattern = _bound_pattern(lvar, uvar)
    con_pattern = _bound_pattern(lcon, ucon)
    _check_bound_pattern(var_pattern, con_pattern)
    ifix, ilow, iupp, irng, ifree, iinf =
        variable_bounds_analysis ? _bound_partitions(var_pattern) : ntuple(_ -> Int[], 6)
    jfix, jlow, jupp, jrng, jfree, jinf =
        ncon > 0 && constraint_bounds_analysis ? _bound_partitions(con_pattern) : ntuple(_ -> Int[], 6)

    return ExtNLPModelMeta{eltype(M), M}(
        nbatch, nvar, x0, lvar, uvar, ifix, ilow, iupp, irng, ifree, iinf, nlvb, nlvo, nlvc,
        ncon, y0, lcon, ucon, jfix, jlow, jupp, jrng, jfree, jinf,
        nnzo, nnzj, lin_nnzj, nln_nnzj, nnzh, length(lin), length(nln), lin, nln,
        minimize, islp, name, variable_bounds_analysis, constraint_bounds_analysis, sparse_jacobian, sparse_hessian,
        grad_available, jac_available, hess_available, jprod_available, jtprod_available, hprod_available,
    )
end

function ExtNLPModelMeta(
        meta::AbstractExtNLPModelMeta{T, M};
        nbatch::Int = get_nbatch(meta),
        nvar::Int = get_nvar(meta),
        x0::M = get_x0(meta),
        lvar::M = get_lvar(meta),
        uvar::M = get_uvar(meta),
        nlvb::Int = get_nlvb(meta),
        nlvo::Int = get_nlvo(meta),
        nlvc::Int = get_nlvc(meta),
        ncon::Int = get_ncon(meta),
        y0::M = get_y0(meta),
        lcon::M = get_lcon(meta),
        ucon::M = get_ucon(meta),
        nnzo::Int = get_nnzo(meta),
        nnzj::Int = get_nnzj(meta),
        lin_nnzj::Int = get_lin_nnzj(meta),
        nln_nnzj::Int = get_nln_nnzj(meta),
        nnzh::Int = get_nnzh(meta),
        lin::AbstractVector{<:Integer} = get_lin(meta),
        minimize::Bool = get_minimize(meta),
        islp::Bool = get_islp(meta),
        name::String = get_name(meta),
        variable_bounds_analysis::Bool = get_variable_bounds_analysis(meta),
        constraint_bounds_analysis::Bool = get_constraint_bounds_analysis(meta),
        sparse_jacobian::Bool = get_sparse_jacobian(meta),
        sparse_hessian::Bool = get_sparse_hessian(meta),
        grad_available::Bool = get_grad_available(meta),
        jac_available::Bool = get_jac_available(meta),
        hess_available::Bool = get_hess_available(meta),
        jprod_available::Bool = get_jprod_available(meta),
        jtprod_available::Bool = get_jtprod_available(meta),
        hprod_available::Bool = get_hprod_available(meta),
    ) where {T, M <: AbstractMatrix{T}}
    return ExtNLPModelMeta(
        nbatch, nvar;
        x0, lvar, uvar, nlvb, nlvo, nlvc, ncon, y0, lcon, ucon, nnzo, nnzj, lin_nnzj, nln_nnzj, nnzh, lin,
        minimize, islp, name, variable_bounds_analysis, constraint_bounds_analysis, sparse_jacobian,
        sparse_hessian, grad_available, jac_available, hess_available, jprod_available, jtprod_available,
        hprod_available,
    )
end

for field in filter(!=(:nbatch), fieldnames(ExtNLPModelMeta))
    meth = Symbol("get_", field)
    @eval NLPModels.$meth(meta::AbstractExtNLPModelMeta) = getproperty(meta, $(QuoteNode(field)))
    @eval NLPModels.$meth(nlp::AbstractExtNLPModel) = NLPModels.$meth(nlp.meta)
end

"""
    get_nbatch(nlp)
    get_nbatch(meta)

Return the number of instances in the batch, the number of columns of the data matrices.
"""
get_nbatch(meta::AbstractExtNLPModelMeta) = meta.nbatch
get_nbatch(nlp::AbstractExtNLPModel) = get_nbatch(nlp.meta)

"""
    check_bound_pattern(nlp)
    check_bound_pattern(meta)

Throw an `ArgumentError` unless all instances share the bound pattern: each variable and each
constraint is in the same bound partitions (`ifix`, `ilow`, `iupp`, `irng`, `ifree`, `iinf` and
`jfix`, `jlow`, `jupp`, `jrng`, `jfree`, `jinf`, as in `NLPModelMeta`) in every instance, and in the
partitions stored in the meta when they are computed.
"""
function check_bound_pattern(nlp::Union{AbstractExtNLPModelMeta, AbstractExtNLPModel})
    var_pattern = _bound_pattern(get_lvar(nlp), get_uvar(nlp))
    con_pattern = _bound_pattern(get_lcon(nlp), get_ucon(nlp))
    _check_bound_pattern(var_pattern, con_pattern)
    var_partitions = (get_ifix(nlp), get_ilow(nlp), get_iupp(nlp), get_irng(nlp), get_ifree(nlp), get_iinf(nlp))
    con_partitions = (get_jfix(nlp), get_jlow(nlp), get_jupp(nlp), get_jrng(nlp), get_jfree(nlp), get_jinf(nlp))
    if get_variable_bounds_analysis(nlp) && _bound_partitions(var_pattern) != var_partitions
        throw(ArgumentError("variable bound pattern differs from the partitions in the meta"))
    end
    if get_constraint_bounds_analysis(nlp) && _bound_partitions(con_pattern) != con_partitions
        throw(ArgumentError("constraint bound pattern differs from the partitions in the meta"))
    end
    return nothing
end

function _check_bound_pattern(var_pattern::AbstractMatrix, con_pattern::AbstractMatrix)
    _same_columns(var_pattern) || throw(ArgumentError("variable bound pattern differs across instances"))
    _same_columns(con_pattern) || throw(ArgumentError("constraint bound pattern differs across instances"))
    return nothing
end

_same_columns(P::AbstractMatrix) = all(P .== view(P, :, 1:1))

# Pattern code per entry: one bit per bound partition of `NLPModelMeta`, fix, low, upp, rng, free, inf.
function _bound_pattern(L::AbstractMatrix, U::AbstractMatrix)
    lo, hi = eltype(L)(-Inf), eltype(L)(Inf)
    return @. 0x01 * (L == U) + 0x02 * ((L > lo) & (U == hi)) + 0x04 * ((L == lo) & (U < hi)) +
        0x08 * ((L > lo) & (U < hi) & (L < U)) + 0x10 * ((L == lo) & (U == hi)) + 0x20 * (L > U)
end

# Bound partitions from the first column of the pattern, copied to the host.
function _bound_partitions(P::AbstractMatrix{UInt8})
    p = Array(view(P, :, 1))
    return ntuple(k -> findall(c -> c & (0x01 << (k - 1)) != 0, p), 6)
end
