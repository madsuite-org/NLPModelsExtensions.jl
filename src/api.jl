"""
    f = obj!(nlp, X, f)

Evaluate the objective function ``f(x)`` at the columns of `X`, overwriting `f` of length `nbatch`.
"""
obj!

"""
    f = obj(nlp, X)

Evaluate the objective function ``f(x)`` at the columns of `X`, a vector of length `nbatch`.
"""
function obj(nlp::AbstractExtNLPModel, X::AbstractMatrix)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    return obj!(nlp, X, _alloc(nlp, get_nbatch(nlp)))
end

"""
    G = grad!(nlp, X, G)

Evaluate the gradient of the objective function ``∇f(x)`` at the columns of `X`, overwriting `G` (`nvar × nbatch`).
"""
grad!

"""
    G = grad(nlp, X)

Evaluate the gradient of the objective function ``∇f(x)`` at the columns of `X`, `nvar × nbatch`.
"""
function grad(nlp::AbstractExtNLPModel, X::AbstractMatrix)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    return grad!(nlp, X, _alloc(nlp, get_nvar(nlp), get_nbatch(nlp)))
end

"""
    C = cons!(nlp, X, C)

Evaluate the constraints ``c(x)`` at the columns of `X`, overwriting `C` (`ncon × nbatch`).
"""
cons!

"""
    C = cons(nlp, X)

Evaluate the constraints ``c(x)`` at the columns of `X`, `ncon × nbatch`.
"""
function cons(nlp::AbstractExtNLPModel, X::AbstractMatrix)
    check_constrained(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    return cons!(nlp, X, _alloc(nlp, get_ncon(nlp), get_nbatch(nlp)))
end

"""
    vals = jac_coord!(nlp, X, vals)

Evaluate the constraints Jacobian ``J(x)`` at the columns of `X` in sparse coordinate format, overwriting `vals` (`nnzj × nbatch`).
"""
jac_coord!

"""
    vals = jac_coord(nlp, X)

Evaluate the constraints Jacobian ``J(x)`` at the columns of `X` in sparse coordinate format, `nnzj × nbatch`.
"""
function jac_coord(nlp::AbstractExtNLPModel, X::AbstractMatrix)
    check_constrained(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    return jac_coord!(nlp, X, _alloc(nlp, get_nnzj(nlp), get_nbatch(nlp)))
end

"""
    vals = hess_coord!(nlp, X, Y, σ, vals)

Evaluate the Lagrangian Hessian ``∇²L(x,y)`` at the columns of `(X, Y)` with objective weights `σ`,
in sparse coordinate format, overwriting `vals` (`nnzh × nbatch`). Only the lower triangle is returned.
"""
hess_coord!

"""
    vals = hess_coord(nlp, X, Y, σ)

Evaluate the Lagrangian Hessian ``∇²L(x,y)`` at the columns of `(X, Y)` with objective weights `σ`,
in sparse coordinate format, `nnzh × nbatch`. Only the lower triangle is returned.
"""
function hess_coord(nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector)
    check_constrained(nlp)
    _check_hess_args(nlp, X, Y, σ)
    return hess_coord!(nlp, X, Y, σ, _alloc(nlp, get_nnzh(nlp), get_nbatch(nlp)))
end

"""
    jac_structure!(nlp, rows, cols)

Return the structure of the constraints Jacobian, shared by the instances, in sparse coordinate format in place.
"""
jac_structure!

"""
    (rows, cols) = jac_structure(nlp)

Return the structure of the constraints Jacobian, shared by the instances, in sparse coordinate format.
"""
function jac_structure(nlp::AbstractExtNLPModel)
    check_constrained(nlp)
    rows = Vector{Int}(undef, get_nnzj(nlp))
    cols = Vector{Int}(undef, get_nnzj(nlp))
    return jac_structure!(nlp, rows, cols)
end

"""
    hess_structure!(nlp, rows, cols)

Return the structure of the lower triangle of the Lagrangian Hessian, shared by the instances, in sparse coordinate format in place.
"""
hess_structure!

"""
    (rows, cols) = hess_structure(nlp)

Return the structure of the lower triangle of the Lagrangian Hessian, shared by the instances, in sparse coordinate format.
"""
function hess_structure(nlp::AbstractExtNLPModel)
    rows = Vector{Int}(undef, get_nnzh(nlp))
    cols = Vector{Int}(undef, get_nnzh(nlp))
    return hess_structure!(nlp, rows, cols)
end

"""
    vals = hess_coord!(nlp, X, σ, vals)

Evaluate the objective Hessian ``∇²f(x)`` at the columns of `X` with objective weights `σ`,
in sparse coordinate format, overwriting `vals` (`nnzh × nbatch`). Only the lower triangle is returned.
This function allocates.
"""
function hess_coord!(nlp::AbstractExtNLPModel, X::AbstractMatrix, σ::AbstractVector, vals::AbstractMatrix)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    @lencheck get_nbatch(nlp) σ
    @sizecheck get_nnzh(nlp) get_nbatch(nlp) vals
    Y = fill!(_alloc(nlp, get_ncon(nlp), get_nbatch(nlp)), 0)
    return hess_coord!(nlp, X, Y, σ, vals)
end

"""
    vals = hess_coord(nlp, X, σ)

Evaluate the objective Hessian ``∇²f(x)`` at the columns of `X` with objective weights `σ`,
in sparse coordinate format, `nnzh × nbatch`. Only the lower triangle is returned.
"""
function hess_coord(nlp::AbstractExtNLPModel, X::AbstractMatrix, σ::AbstractVector)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    @lencheck get_nbatch(nlp) σ
    return hess_coord!(nlp, X, σ, _alloc(nlp, get_nnzh(nlp), get_nbatch(nlp)))
end

"""
    JV = jprod(nlp, X, V)

Evaluate the Jacobian-vector product ``J(x)v`` at the columns of `X` and `V`.
`V` is `nvar × nbatch`, or `nvar × d × nbatch` for `d` directions per instance, and `JV` has `ncon` rows.
"""
function jprod(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions)
    check_constrained(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    _check_directions(nlp, V, get_nvar(nlp))
    return jprod!(nlp, X, V, _alloc_product(nlp, V, get_ncon(nlp)))
end

"""
    JV = jprod!(nlp, X, V, JV)

Evaluate the Jacobian-vector product ``J(x)v`` at the columns of `X` and `V` in place.
This function allocates.
"""
function jprod!(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions, JV::_Directions)
    check_constrained(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, JV, get_ncon(nlp), "JV")
    rows, cols = jac_structure(nlp)
    return jprod!(nlp, rows, cols, jac_coord(nlp, X), V, JV)
end

"""
    JV = jprod!(nlp, rows, cols, vals, V, JV)

Evaluate the Jacobian-vector product ``J(x)v``, where the Jacobian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
"""
function jprod!(
        nlp::AbstractExtNLPModel,
        rows::AbstractVector{<:Integer},
        cols::AbstractVector{<:Integer},
        vals::AbstractMatrix,
        V::_Directions,
        JV::_Directions,
    )
    check_constrained(nlp)
    @lencheck get_nnzj(nlp) rows cols
    @sizecheck get_nnzj(nlp) get_nbatch(nlp) vals
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, JV, get_ncon(nlp), "JV")
    increment!(nlp, :neval_jprod)
    return _coo_prod!(coo_prod!, rows, cols, vals, V, JV)
end

"""
    JtV = jtprod(nlp, X, V)

Evaluate the transposed-Jacobian-vector product ``J(x)^Tv`` at the columns of `X` and `V`.
`V` is `ncon × nbatch`, or `ncon × d × nbatch` for `d` directions per instance, and `JtV` has `nvar` rows.
"""
function jtprod(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions)
    check_constrained(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    _check_directions(nlp, V, get_ncon(nlp))
    return jtprod!(nlp, X, V, _alloc_product(nlp, V, get_nvar(nlp)))
end

"""
    JtV = jtprod!(nlp, X, V, JtV)

Evaluate the transposed-Jacobian-vector product ``J(x)^Tv`` at the columns of `X` and `V` in place.
This function allocates.
"""
function jtprod!(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions, JtV::_Directions)
    check_constrained(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    _check_directions(nlp, V, get_ncon(nlp))
    _check_product(V, JtV, get_nvar(nlp), "JtV")
    rows, cols = jac_structure(nlp)
    return jtprod!(nlp, rows, cols, jac_coord(nlp, X), V, JtV)
end

"""
    JtV = jtprod!(nlp, rows, cols, vals, V, JtV)

Evaluate the transposed-Jacobian-vector product ``J(x)^Tv``, where the Jacobian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
"""
function jtprod!(
        nlp::AbstractExtNLPModel,
        rows::AbstractVector{<:Integer},
        cols::AbstractVector{<:Integer},
        vals::AbstractMatrix,
        V::_Directions,
        JtV::_Directions,
    )
    check_constrained(nlp)
    @lencheck get_nnzj(nlp) rows cols
    @sizecheck get_nnzj(nlp) get_nbatch(nlp) vals
    _check_directions(nlp, V, get_ncon(nlp))
    _check_product(V, JtV, get_nvar(nlp), "JtV")
    increment!(nlp, :neval_jtprod)
    return _coo_prod!(coo_prod!, cols, rows, vals, V, JtV)
end

"""
    HV = hprod(nlp, X, Y, V, σ)

Evaluate the Lagrangian Hessian-vector product ``∇²L(x,y)v`` at the columns of `(X, Y)` and `V`, with objective weights `σ`.
`V` is `nvar × nbatch`, or `nvar × d × nbatch` for `d` directions per instance.
"""
function hprod(nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, V::_Directions, σ::AbstractVector)
    check_constrained(nlp)
    _check_hess_args(nlp, X, Y, σ)
    _check_directions(nlp, V, get_nvar(nlp))
    return hprod!(nlp, X, Y, V, σ, _alloc_product(nlp, V, get_nvar(nlp)))
end

"""
    HV = hprod!(nlp, X, Y, V, σ, HV)

Evaluate the Lagrangian Hessian-vector product ``∇²L(x,y)v`` at the columns of `(X, Y)` and `V`, with objective weights `σ`, in place.
This function allocates.
"""
function hprod!(
        nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, V::_Directions, σ::AbstractVector, HV::_Directions,
    )
    _check_hess_args(nlp, X, Y, σ)
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, HV, get_nvar(nlp), "HV")
    rows, cols = hess_structure(nlp)
    vals = hess_coord!(nlp, X, Y, σ, _alloc(nlp, get_nnzh(nlp), get_nbatch(nlp)))
    return hprod!(nlp, rows, cols, vals, V, HV)
end

"""
    HV = hprod(nlp, X, V, σ)

Evaluate the objective Hessian-vector product ``∇²f(x)v`` at the columns of `X` and `V`, with objective weights `σ`.
"""
function hprod(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions, σ::AbstractVector)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    @lencheck get_nbatch(nlp) σ
    _check_directions(nlp, V, get_nvar(nlp))
    return hprod!(nlp, X, V, σ, _alloc_product(nlp, V, get_nvar(nlp)))
end

"""
    HV = hprod!(nlp, X, V, σ, HV)

Evaluate the objective Hessian-vector product ``∇²f(x)v`` at the columns of `X` and `V`, with objective weights `σ`, in place.
This function allocates.
"""
function hprod!(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions, σ::AbstractVector, HV::_Directions)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    @lencheck get_nbatch(nlp) σ
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, HV, get_nvar(nlp), "HV")
    Y = fill!(_alloc(nlp, get_ncon(nlp), get_nbatch(nlp)), 0)
    return hprod!(nlp, X, Y, V, σ, HV)
end

"""
    HV = hprod!(nlp, rows, cols, vals, V, HV)

Evaluate the Hessian-vector product, where the lower triangle of the Hessian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
"""
function hprod!(
        nlp::AbstractExtNLPModel,
        rows::AbstractVector{<:Integer},
        cols::AbstractVector{<:Integer},
        vals::AbstractMatrix,
        V::_Directions,
        HV::_Directions,
    )
    @lencheck get_nnzh(nlp) rows cols
    @sizecheck get_nnzh(nlp) get_nbatch(nlp) vals
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, HV, get_nvar(nlp), "HV")
    increment!(nlp, :neval_hprod)
    return _coo_prod!(coo_sym_prod!, cols, rows, vals, V, HV)
end
