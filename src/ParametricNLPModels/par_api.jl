export get_par, set_par!, grad_par, grad_par!
export jac_par_structure!, jac_par_structure, jac_par_coord!, jac_par_coord
export jprod_par, jprod_par!, jtprod_par, jtprod_par!
export hess_par_structure!, hess_par_structure, hess_par_coord!, hess_par_coord
export hprod_par, hprod_par!, htprod_par, htprod_par!

const LAGRANGIAN_HESSIAN_PAR = raw"""
```math
∂²L/∂x∂θ(x,y) = σ ∂²f/∂x∂θ(x) + \sum_i yᵢ ∂²cᵢ/∂x∂θ(x),
```
with `σ` the objective weight of the instance"""

"""
    Θ = get_par(nlp)

Return the parameters, a `npar × nbatch` matrix with one column per instance.
Defaults to an empty matrix when `npar = 0`.
"""
function get_par(nlp::AbstractExtNLPModel)
    get_npar(nlp) == 0 || _not_implemented(get_par, nlp)
    return _alloc(nlp, 0, get_nbatch(nlp))
end

"""
    set_par!(nlp, Θ)

Set the parameters to the `npar × nbatch` matrix `Θ`. Defaults to doing nothing when `npar = 0`.
The model keeps the bound pattern when `Θ` changes the bounds, see [`check_bound_pattern`](@ref).
"""
function set_par!(nlp::AbstractExtNLPModel, Θ::AbstractMatrix)
    get_npar(nlp) == 0 || _not_implemented(set_par!, nlp)
    @sizecheck 0 get_nbatch(nlp) Θ
    return nlp
end

"""
    G = grad_par!(nlp, X, G)

Evaluate ``∂f/∂θ(x)``, the gradient of the objective function with respect to the parameters, at the columns of `X`, overwriting `G` (`npar × nbatch`).
Defaults to zero when `nnzo_par = 0`.
"""
function grad_par!(nlp::AbstractExtNLPModel, X::AbstractMatrix, G::AbstractMatrix)
    check_parametric(nlp)
    (get_grad_par_available(nlp) && get_nnzo_par(nlp) == 0) || _not_implemented(grad_par!, nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    @sizecheck get_npar(nlp) get_nbatch(nlp) G
    return fill!(G, zero(eltype(G)))
end

"""
    G = grad_par(nlp, X)

Evaluate ``∂f/∂θ(x)``, the gradient of the objective function with respect to the parameters, at the columns of `X`, `npar × nbatch`.
"""
function grad_par(nlp::AbstractExtNLPModel, X::AbstractMatrix)
    check_parametric(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    return grad_par!(nlp, X, _alloc(nlp, get_npar(nlp), get_nbatch(nlp)))
end

"""
    jac_par_structure!(nlp, rows, cols)

Return the structure of the constraints Jacobian with respect to the parameters ``∂c/∂θ`` in sparse coordinate format in place.
Defaults to an empty structure when `nnzj_par = 0`.
"""
function jac_par_structure!(nlp::AbstractExtNLPModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    check_parametric(nlp)
    (get_jac_par_available(nlp) && get_nnzj_par(nlp) == 0) || _not_implemented(jac_par_structure!, nlp)
    @lencheck get_nnzj_par(nlp) rows cols
    return rows, cols
end

"""
    (rows,cols) = jac_par_structure(nlp)

Return the structure of the constraints Jacobian with respect to the parameters ``∂c/∂θ`` in sparse coordinate format.
"""
function jac_par_structure(nlp::AbstractExtNLPModel)
    check_parametric(nlp)
    nnzj = get_nnzj_par(nlp)
    rows = Vector{Int}(undef, nnzj)
    cols = Vector{Int}(undef, nnzj)
    return jac_par_structure!(nlp, rows, cols)
end

"""
    V = jac_par_coord!(nlp, X, V)

Evaluate ``∂c/∂θ(x)``, the constraints Jacobian with respect to the parameters, at the columns of `X` in sparse coordinate format, overwriting `V` (`nnzj_par × nbatch`).
Defaults to doing nothing when `nnzj_par = 0`.
"""
function jac_par_coord!(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::AbstractMatrix)
    check_parametric(nlp)
    (get_jac_par_available(nlp) && get_nnzj_par(nlp) == 0) || _not_implemented(jac_par_coord!, nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    @sizecheck get_nnzj_par(nlp) get_nbatch(nlp) V
    return V
end

"""
    V = jac_par_coord(nlp, X)

Evaluate ``∂c/∂θ(x)``, the constraints Jacobian with respect to the parameters, at the columns of `X` in sparse coordinate format, `nnzj_par × nbatch`.
"""
function jac_par_coord(nlp::AbstractExtNLPModel, X::AbstractMatrix)
    check_parametric(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    return jac_par_coord!(nlp, X, _alloc(nlp, get_nnzj_par(nlp), get_nbatch(nlp)))
end

"""
    JV = jprod_par(nlp, X, V)

Evaluate ``∂c/∂θ(x)v``, the Jacobian-vector product with respect to the parameters, at the columns of `X` and `V`.
`V` is `npar × nbatch`, or `npar × d × nbatch` for `d` directions per instance, and `JV` has `ncon` rows.
"""
function jprod_par(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions)
    check_parametric(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    _check_directions(nlp, V, get_npar(nlp))
    return jprod_par!(nlp, X, V, _alloc_product(nlp, V, get_ncon(nlp)))
end

"""
    JV = jprod_par!(nlp, X, V, JV)

Evaluate ``∂c/∂θ(x)v``, the Jacobian-vector product with respect to the parameters, at the columns of `X` and `V` in place.
This function allocates.
"""
function jprod_par!(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions, JV::_Directions)
    check_parametric(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    _check_directions(nlp, V, get_npar(nlp))
    _check_product(V, JV, get_ncon(nlp), "JV")
    rows, cols = jac_par_structure(nlp)
    vals = jac_par_coord(nlp, X)
    return jprod_par!(nlp, rows, cols, vals, V, JV)
end

"""
    JV = jprod_par!(nlp, rows, cols, vals, V, JV)

Evaluate ``∂c/∂θ(x)v``, the Jacobian-vector product with respect to the parameters, where the Jacobian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
"""
function jprod_par!(
        nlp::AbstractExtNLPModel,
        rows::AbstractVector{<:Integer},
        cols::AbstractVector{<:Integer},
        vals::AbstractMatrix,
        V::_Directions,
        JV::_Directions,
    )
    check_parametric(nlp)
    @lencheck get_nnzj_par(nlp) rows cols
    @sizecheck get_nnzj_par(nlp) get_nbatch(nlp) vals
    _check_directions(nlp, V, get_npar(nlp))
    _check_product(V, JV, get_ncon(nlp), "JV")
    return _coo_prod!(coo_prod!, rows, cols, vals, V, JV)
end

"""
    JtV = jtprod_par(nlp, X, V)

Evaluate ``∂c/∂θ(x)^Tv``, the transposed-Jacobian-vector product with respect to the parameters, at the columns of `X` and `V`.
`V` is `ncon × nbatch`, or `ncon × d × nbatch` for `d` directions per instance, and `JtV` has `npar` rows.
"""
function jtprod_par(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions)
    check_parametric(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    _check_directions(nlp, V, get_ncon(nlp))
    return jtprod_par!(nlp, X, V, _alloc_product(nlp, V, get_npar(nlp)))
end

"""
    JtV = jtprod_par!(nlp, X, V, JtV)

Evaluate ``∂c/∂θ(x)^Tv``, the transposed-Jacobian-vector product with respect to the parameters, at the columns of `X` and `V` in place.
This function allocates.
"""
function jtprod_par!(nlp::AbstractExtNLPModel, X::AbstractMatrix, V::_Directions, JtV::_Directions)
    check_parametric(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    _check_directions(nlp, V, get_ncon(nlp))
    _check_product(V, JtV, get_npar(nlp), "JtV")
    rows, cols = jac_par_structure(nlp)
    vals = jac_par_coord(nlp, X)
    return jtprod_par!(nlp, rows, cols, vals, V, JtV)
end

"""
    JtV = jtprod_par!(nlp, rows, cols, vals, V, JtV)

Evaluate ``∂c/∂θ(x)^Tv``, the transposed-Jacobian-vector product with respect to the parameters, where the Jacobian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
"""
function jtprod_par!(
        nlp::AbstractExtNLPModel,
        rows::AbstractVector{<:Integer},
        cols::AbstractVector{<:Integer},
        vals::AbstractMatrix,
        V::_Directions,
        JtV::_Directions,
    )
    check_parametric(nlp)
    @lencheck get_nnzj_par(nlp) rows cols
    @sizecheck get_nnzj_par(nlp) get_nbatch(nlp) vals
    _check_directions(nlp, V, get_ncon(nlp))
    _check_product(V, JtV, get_npar(nlp), "JtV")
    return _coo_prod!(coo_prod!, cols, rows, vals, V, JtV)
end

"""
    hess_par_structure!(nlp, rows, cols)

Return the structure of the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ`` in sparse coordinate format in place.
Defaults to an empty structure when `nnzh_par = 0`.
"""
function hess_par_structure!(nlp::AbstractExtNLPModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    check_parametric(nlp)
    (get_hess_par_available(nlp) && get_nnzh_par(nlp) == 0) || _not_implemented(hess_par_structure!, nlp)
    @lencheck get_nnzh_par(nlp) rows cols
    return rows, cols
end

"""
    (rows,cols) = hess_par_structure(nlp)

Return the structure of the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ`` in sparse coordinate format.
"""
function hess_par_structure(nlp::AbstractExtNLPModel)
    check_parametric(nlp)
    nnzh = get_nnzh_par(nlp)
    rows = Vector{Int}(undef, nnzh)
    cols = Vector{Int}(undef, nnzh)
    return hess_par_structure!(nlp, rows, cols)
end

"""
    V = hess_par_coord!(nlp, X, Y, σ, V)

Evaluate the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ(x,y)`` at the columns of `(X, Y)` in sparse coordinate format,
with the objective of instance `k` scaled by `σ[k]`, i.e.,
$(LAGRANGIAN_HESSIAN_PAR), overwriting `V` (`nnzh_par × nbatch`).
Defaults to doing nothing when `nnzh_par = 0`.
"""
function hess_par_coord!(
        nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector, V::AbstractMatrix,
    )
    check_parametric(nlp)
    (get_hess_par_available(nlp) && get_nnzh_par(nlp) == 0) || _not_implemented(hess_par_coord!, nlp)
    _check_hess_args(nlp, X, Y, σ)
    @sizecheck get_nnzh_par(nlp) get_nbatch(nlp) V
    return V
end

"""
    V = hess_par_coord(nlp, X, Y, σ)

Evaluate the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ(x,y)`` at the columns of `(X, Y)` in sparse coordinate format,
with the objective of instance `k` scaled by `σ[k]`, i.e.,
$(LAGRANGIAN_HESSIAN_PAR), `nnzh_par × nbatch`.
"""
function hess_par_coord(nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector)
    check_parametric(nlp)
    _check_hess_args(nlp, X, Y, σ)
    return hess_par_coord!(nlp, X, Y, σ, _alloc(nlp, get_nnzh_par(nlp), get_nbatch(nlp)))
end

"""
    HV = hprod_par(nlp, X, Y, V, σ)

Evaluate the product of the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ(x,y)`` at the columns of `(X, Y)` with the columns of `V`,
with the objective of instance `k` scaled by `σ[k]`, where the Lagrangian Hessian ``∂²L/∂x∂θ(x,y)`` is
$(LAGRANGIAN_HESSIAN_PAR).
`V` is `npar × nbatch`, or `npar × d × nbatch` for `d` directions per instance, and `HV` has `nvar` rows.
"""
function hprod_par(nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, V::_Directions, σ::AbstractVector)
    check_parametric(nlp)
    _check_hess_args(nlp, X, Y, σ)
    _check_directions(nlp, V, get_npar(nlp))
    return hprod_par!(nlp, X, Y, V, σ, _alloc_product(nlp, V, get_nvar(nlp)))
end

"""
    HV = hprod_par!(nlp, X, Y, V, σ, HV)

Evaluate the product of the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ(x,y)`` at the columns of `(X, Y)` with the columns of `V` in place,
with the objective of instance `k` scaled by `σ[k]`, where the Lagrangian Hessian ``∂²L/∂x∂θ(x,y)`` is
$(LAGRANGIAN_HESSIAN_PAR).
This function allocates.
"""
function hprod_par!(
        nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, V::_Directions, σ::AbstractVector, HV::_Directions,
    )
    check_parametric(nlp)
    _check_hess_args(nlp, X, Y, σ)
    _check_directions(nlp, V, get_npar(nlp))
    _check_product(V, HV, get_nvar(nlp), "HV")
    rows, cols = hess_par_structure(nlp)
    vals = hess_par_coord(nlp, X, Y, σ)
    return hprod_par!(nlp, rows, cols, vals, V, HV)
end

"""
    HV = hprod_par!(nlp, rows, cols, vals, V, HV)

Evaluate the product of the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ``, given for instance `k` by `(rows, cols, vals[:, k])` in triplet format, with the columns of `V` in place.
"""
function hprod_par!(
        nlp::AbstractExtNLPModel,
        rows::AbstractVector{<:Integer},
        cols::AbstractVector{<:Integer},
        vals::AbstractMatrix,
        V::_Directions,
        HV::_Directions,
    )
    check_parametric(nlp)
    @lencheck get_nnzh_par(nlp) rows cols
    @sizecheck get_nnzh_par(nlp) get_nbatch(nlp) vals
    _check_directions(nlp, V, get_npar(nlp))
    _check_product(V, HV, get_nvar(nlp), "HV")
    return _coo_prod!(coo_prod!, rows, cols, vals, V, HV)
end

"""
    HtV = htprod_par(nlp, X, Y, V, σ)

Evaluate the product of the transposed Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ(x,y)^T`` at the columns of `(X, Y)` with the columns of `V`,
with the objective of instance `k` scaled by `σ[k]`, where the Lagrangian Hessian ``∂²L/∂x∂θ(x,y)`` is
$(LAGRANGIAN_HESSIAN_PAR).
`V` is `nvar × nbatch`, or `nvar × d × nbatch` for `d` directions per instance, and `HtV` has `npar` rows.
"""
function htprod_par(nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, V::_Directions, σ::AbstractVector)
    check_parametric(nlp)
    _check_hess_args(nlp, X, Y, σ)
    _check_directions(nlp, V, get_nvar(nlp))
    return htprod_par!(nlp, X, Y, V, σ, _alloc_product(nlp, V, get_npar(nlp)))
end

"""
    HtV = htprod_par!(nlp, X, Y, V, σ, HtV)

Evaluate the product of the transposed Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ(x,y)^T`` at the columns of `(X, Y)` with the columns of `V` in place,
with the objective of instance `k` scaled by `σ[k]`, where the Lagrangian Hessian ``∂²L/∂x∂θ(x,y)`` is
$(LAGRANGIAN_HESSIAN_PAR).
This function allocates.
"""
function htprod_par!(
        nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, V::_Directions, σ::AbstractVector, HtV::_Directions,
    )
    check_parametric(nlp)
    _check_hess_args(nlp, X, Y, σ)
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, HtV, get_npar(nlp), "HtV")
    rows, cols = hess_par_structure(nlp)
    vals = hess_par_coord(nlp, X, Y, σ)
    return htprod_par!(nlp, rows, cols, vals, V, HtV)
end

"""
    HtV = htprod_par!(nlp, rows, cols, vals, V, HtV)

Evaluate the product of the transposed Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ^T``, given for instance `k` by `(rows, cols, vals[:, k])` in triplet format, with the columns of `V` in place.
"""
function htprod_par!(
        nlp::AbstractExtNLPModel,
        rows::AbstractVector{<:Integer},
        cols::AbstractVector{<:Integer},
        vals::AbstractMatrix,
        V::_Directions,
        HtV::_Directions,
    )
    check_parametric(nlp)
    @lencheck get_nnzh_par(nlp) rows cols
    @sizecheck get_nnzh_par(nlp) get_nbatch(nlp) vals
    _check_directions(nlp, V, get_nvar(nlp))
    _check_product(V, HtV, get_npar(nlp), "HtV")
    return _coo_prod!(coo_prod!, cols, rows, vals, V, HtV)
end
