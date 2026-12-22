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
If `Θ` changes the bounds, the bound pattern must stay the same, see [`check_bound_pattern`](@ref).
"""
function set_par!(nlp::AbstractExtNLPModel, Θ::AbstractMatrix)
    get_npar(nlp) == 0 || _not_implemented(set_par!, nlp)
    @sizecheck 0 get_nbatch(nlp) Θ
    return nlp
end

"""
    G = grad_par!(nlp, X, G)

Evaluate the gradient of the objective function with respect to the parameters ``∂f/∂θ(x)`` at the columns of `X`, overwriting `G` (`npar × nbatch`).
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

Evaluate the gradient of the objective function with respect to the parameters ``∂f/∂θ(x)`` at the columns of `X`, `npar × nbatch`.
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
    vals = jac_par_coord!(nlp, X, vals)

Evaluate the constraints Jacobian with respect to the parameters ``∂c/∂θ(x)`` at the columns of `X` in sparse coordinate format, overwriting `vals` (`nnzj_par × nbatch`).
Defaults to doing nothing when `nnzj_par = 0`.
"""
function jac_par_coord!(nlp::AbstractExtNLPModel, X::AbstractMatrix, vals::AbstractMatrix)
    check_parametric(nlp)
    (get_jac_par_available(nlp) && get_nnzj_par(nlp) == 0) || _not_implemented(jac_par_coord!, nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    @sizecheck get_nnzj_par(nlp) get_nbatch(nlp) vals
    return vals
end

"""
    vals = jac_par_coord(nlp, X)

Evaluate the constraints Jacobian with respect to the parameters ``∂c/∂θ(x)`` at the columns of `X` in sparse coordinate format, `nnzj_par × nbatch`.
"""
function jac_par_coord(nlp::AbstractExtNLPModel, X::AbstractMatrix)
    check_parametric(nlp)
    @sizecheck get_nvar(nlp) get_nbatch(nlp) X
    return jac_par_coord!(nlp, X, _alloc(nlp, get_nnzj_par(nlp), get_nbatch(nlp)))
end

"""
    JV = jprod_par(nlp, X, V)

Evaluate the Jacobian-vector product with respect to the parameters ``∂c/∂θ(x)v`` at the columns of `X` and `V`.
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

Evaluate the Jacobian-vector product with respect to the parameters ``∂c/∂θ(x)v`` at the columns of `X` and `V` in place.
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

Evaluate the Jacobian-vector product with respect to the parameters ``∂c/∂θ(x)v``, where the Jacobian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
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

Evaluate the transposed-Jacobian-vector product with respect to the parameters ``∂c/∂θ(x)^Tv`` at the columns of `X` and `V`.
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

Evaluate the transposed-Jacobian-vector product with respect to the parameters ``∂c/∂θ(x)^Tv`` at the columns of `X` and `V` in place.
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

Evaluate the transposed-Jacobian-vector product with respect to the parameters ``∂c/∂θ(x)^Tv``, where the Jacobian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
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
    vals = hess_par_coord!(nlp, X, Y, σ, vals)

Evaluate the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ(x,y)`` at the columns of `(X, Y)` in sparse coordinate format, overwriting `vals` (`nnzh_par × nbatch`), where
$(LAGRANGIAN_HESSIAN_PAR).
Defaults to doing nothing when `nnzh_par = 0`.
"""
function hess_par_coord!(
        nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector, vals::AbstractMatrix,
    )
    check_parametric(nlp)
    (get_hess_par_available(nlp) && get_nnzh_par(nlp) == 0) || _not_implemented(hess_par_coord!, nlp)
    _check_hess_args(nlp, X, Y, σ)
    @sizecheck get_nnzh_par(nlp) get_nbatch(nlp) vals
    return vals
end

"""
    vals = hess_par_coord(nlp, X, Y, σ)

Evaluate the Lagrangian Hessian with respect to the variables and the parameters ``∂²L/∂x∂θ(x,y)`` at the columns of `(X, Y)` in sparse coordinate format, `nnzh_par × nbatch`, where
$(LAGRANGIAN_HESSIAN_PAR).
"""
function hess_par_coord(nlp::AbstractExtNLPModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector)
    check_parametric(nlp)
    _check_hess_args(nlp, X, Y, σ)
    return hess_par_coord!(nlp, X, Y, σ, _alloc(nlp, get_nnzh_par(nlp), get_nbatch(nlp)))
end

"""
    HV = hprod_par(nlp, X, Y, V, σ)

Evaluate the Hessian-vector product ``∂²L/∂x∂θ(x,y)v`` at the columns of `(X, Y)` and `V`, where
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

Evaluate the Hessian-vector product ``∂²L/∂x∂θ(x,y)v`` at the columns of `(X, Y)` and `V` in place, where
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

Evaluate the Hessian-vector product ``∂²L/∂x∂θ(x,y)v``, where the Hessian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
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

Evaluate the transposed-Hessian-vector product ``∂²L/∂x∂θ(x,y)^Tv`` at the columns of `(X, Y)` and `V`, where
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

Evaluate the transposed-Hessian-vector product ``∂²L/∂x∂θ(x,y)^Tv`` at the columns of `(X, Y)` and `V` in place, where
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

Evaluate the transposed-Hessian-vector product ``∂²L/∂x∂θ(x,y)^Tv``, where the Hessian of instance `k` is given by `(rows, cols, vals[:, k])` in triplet format.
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

for block in (:lvar, :uvar, :lcon, :ucon)
    nrow = block in (:lvar, :uvar) ? :get_nvar : :get_ncon
    nrowname = block in (:lvar, :uvar) ? "nvar" : "ncon"
    nnz = Symbol("get_nnzj_", block, "_par")
    nnzname = "nnzj_$(block)_par"
    structure!, structure = Symbol(block, "_jac_par_structure!"), Symbol(block, "_jac_par_structure")
    coord!, coord = Symbol(block, "_jac_par_coord!"), Symbol(block, "_jac_par_coord")
    jprod!, jprod = Symbol(block, "_jprod_par!"), Symbol(block, "_jprod_par")
    jtprod!, jtprod = Symbol(block, "_jtprod_par!"), Symbol(block, "_jtprod_par")
    symbol = Dict(:lvar => "x^ℓ", :uvar => "x^u", :lcon => "c^ℓ", :ucon => "c^u")[block]
    name, B = string(block), "∂$symbol/∂θ"
    @eval begin
        export $structure!, $structure, $coord!, $coord, $jprod!, $jprod, $jtprod!, $jtprod

        @doc """
            $($structure!)(nlp, rows, cols)

        Return the structure of the Jacobian of the `$($name)` bounds with respect to the parameters ``$($B)`` in sparse coordinate format in place.
        Defaults to an empty structure when `$($nnzname) = 0`.
        """
        function $structure!(nlp::AbstractExtNLPModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
            check_parametric(nlp)
            $nnz(nlp) == 0 || _not_implemented($structure!, nlp)
            @lencheck $nnz(nlp) rows cols
            return rows, cols
        end

        @doc """
            (rows,cols) = $($structure)(nlp)

        Return the structure of the Jacobian of the `$($name)` bounds with respect to the parameters ``$($B)`` in sparse coordinate format.
        """
        function $structure(nlp::AbstractExtNLPModel)
            check_parametric(nlp)
            n = $nnz(nlp)
            rows = Vector{Int}(undef, n)
            cols = Vector{Int}(undef, n)
            return $structure!(nlp, rows, cols)
        end

        @doc """
            vals = $($coord!)(nlp, vals)

        Evaluate the Jacobian of the `$($name)` bounds with respect to the parameters ``$($B)`` in sparse coordinate format, overwriting `vals` (`$($nnzname) × nbatch`).
        Defaults to doing nothing when `$($nnzname) = 0`.
        """
        function $coord!(nlp::AbstractExtNLPModel, vals::AbstractMatrix)
            check_parametric(nlp)
            $nnz(nlp) == 0 || _not_implemented($coord!, nlp)
            @sizecheck $nnz(nlp) get_nbatch(nlp) vals
            return vals
        end

        @doc """
            vals = $($coord)(nlp)

        Evaluate the Jacobian of the `$($name)` bounds with respect to the parameters ``$($B)`` in sparse coordinate format, `$($nnzname) × nbatch`.
        """
        function $coord(nlp::AbstractExtNLPModel)
            check_parametric(nlp)
            return $coord!(nlp, _alloc(nlp, $nnz(nlp), get_nbatch(nlp)))
        end

        @doc """
            JV = $($jprod)(nlp, V)

        Evaluate the Jacobian-vector product of the `$($name)` bounds with respect to the parameters ``($($B))v`` at the columns of `V`.
        `V` is `npar × nbatch`, or `npar × d × nbatch` for `d` directions per instance.
        """
        function $jprod(nlp::AbstractExtNLPModel, V::_Directions)
            check_parametric(nlp)
            _check_directions(nlp, V, get_npar(nlp))
            return $jprod!(nlp, V, _alloc_product(nlp, V, $nrow(nlp)))
        end

        @doc """
            JV = $($jprod!)(nlp, V, JV)

        Evaluate the Jacobian-vector product of the `$($name)` bounds with respect to the parameters ``($($B))v`` at the columns of `V` in place.
        This function allocates.
        """
        function $jprod!(nlp::AbstractExtNLPModel, V::_Directions, JV::_Directions)
            check_parametric(nlp)
            _check_directions(nlp, V, get_npar(nlp))
            _check_product(V, JV, $nrow(nlp), "JV")
            rows, cols = $structure(nlp)
            vals = $coord(nlp)
            return _coo_prod!(coo_prod!, rows, cols, vals, V, JV)
        end

        @doc """
            JtV = $($jtprod)(nlp, V)

        Evaluate the transposed-Jacobian-vector product of the `$($name)` bounds with respect to the parameters ``($($B))^Tv`` at the columns of `V`.
        `V` is `$($nrowname) × nbatch`, or `$($nrowname) × d × nbatch` for `d` directions per instance.
        """
        function $jtprod(nlp::AbstractExtNLPModel, V::_Directions)
            check_parametric(nlp)
            _check_directions(nlp, V, $nrow(nlp))
            return $jtprod!(nlp, V, _alloc_product(nlp, V, get_npar(nlp)))
        end

        @doc """
            JtV = $($jtprod!)(nlp, V, JtV)

        Evaluate the transposed-Jacobian-vector product of the `$($name)` bounds with respect to the parameters ``($($B))^Tv`` at the columns of `V` in place.
        This function allocates.
        """
        function $jtprod!(nlp::AbstractExtNLPModel, V::_Directions, JtV::_Directions)
            check_parametric(nlp)
            _check_directions(nlp, V, $nrow(nlp))
            _check_product(V, JtV, get_npar(nlp), "JtV")
            rows, cols = $structure(nlp)
            vals = $coord(nlp)
            return _coo_prod!(coo_prod!, cols, rows, vals, V, JtV)
        end
    end
end
