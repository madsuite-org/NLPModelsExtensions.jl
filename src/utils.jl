"""
    @sizecheck m n X Y …

Check that matrices `X`, `Y`, etc. have size `(m, n)`.
"""
macro sizecheck(m, n, vars...)
    exprs = [:(_check_size($(esc(var)), $(string(var)), ($(esc(m)), $(esc(n))))) for var in vars]
    return Expr(:block, exprs...)
end

function _check_size(A::AbstractArray, name::String, dims::Tuple)
    ndims(A) == length(dims) || throw(DimensionError(string(name, " dimensions"), length(dims), ndims(A)))
    for (i, n) in enumerate(dims)
        size(A, i) == n || throw(DimensionError(string(name, " size ", i), n, size(A, i)))
    end
    return nothing
end

# Directions with one column per instance, `m × nbatch`, or `d` per instance, `m × d × nbatch`.
const _Directions = Union{AbstractMatrix, AbstractArray{<:Any, 3}}

_check_directions(nlp, V::_Directions, m::Int, name::String = "V") =
    _check_size(V, name, (m, size(V)[2:(end - 1)]..., get_nbatch(nlp)))

_check_product(V::_Directions, AV::_Directions, m::Int, name::String = "AV") =
    _check_size(AV, name, (m, Base.tail(size(V))...))

_alloc_product(nlp, V::_Directions, m::Int) = _alloc(nlp, m, Base.tail(size(V))...)

function _check_hess_args(nlp, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    @sizecheck get_ncon(nlp) get_nbatch(nlp) Y
    @lencheck get_nbatch(nlp) σ
    return nothing
end

_alloc(nlp, dims::Int...) = similar(get_x0(nlp), dims...)

# View a matrix of directions as `m × 1 × nbatch`.
_as_directions(A::AbstractMatrix) = reshape(A, size(A, 1), 1, size(A, 2))
_as_directions(A::AbstractArray{<:Any, 3}) = A

# Batched sparse coordinate product: column `k` of `AV` is `A(vals[:, k]) * V[:, k]`.
function _coo_prod!(kernel, rows, cols, vals::AbstractMatrix, V::AbstractArray, AV::AbstractArray)
    V3, AV3 = _as_directions(V), _as_directions(AV)
    for k in axes(AV3, 3), j in axes(AV3, 2)
        kernel(rows, cols, view(vals, :, k), view(V3, :, j, k), view(AV3, :, j, k))
    end
    return AV
end

_not_implemented(f, nlp) = error("$(typeof(nlp)) does not implement $f")

const UnconstrainedErrorMessage = "Trying to evaluate constraints, but the problem is unconstrained."

function check_constrained(nlp)
    if unconstrained(nlp)
        throw(error(UnconstrainedErrorMessage))
    end
end

const ParametricErrorMessage = "Trying to evaluate derivatives with respect to the parameters, but the problem does not have any."

function check_parametric(nlp)
    if get_npar(nlp) == 0
        throw(error(ParametricErrorMessage))
    end
end
