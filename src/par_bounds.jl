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

        Return the structure of ``$($B)``, the `$($name)` bounds with respect to the parameters, in sparse coordinate format in place.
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

        Return the structure of ``$($B)``, the `$($name)` bounds with respect to the parameters, in sparse coordinate format.
        """
        function $structure(nlp::AbstractExtNLPModel)
            check_parametric(nlp)
            n = $nnz(nlp)
            rows = Vector{Int}(undef, n)
            cols = Vector{Int}(undef, n)
            return $structure!(nlp, rows, cols)
        end

        @doc """
            V = $($coord!)(nlp, V)

        Evaluate ``$($B)``, the `$($name)` bounds with respect to the parameters, in sparse coordinate format, overwriting `V` (`$($nnzname) × nbatch`).
        Defaults to doing nothing when `$($nnzname) = 0`.
        """
        function $coord!(nlp::AbstractExtNLPModel, V::AbstractMatrix)
            check_parametric(nlp)
            $nnz(nlp) == 0 || _not_implemented($coord!, nlp)
            @sizecheck $nnz(nlp) get_nbatch(nlp) V
            return V
        end

        @doc """
            V = $($coord)(nlp)

        Evaluate ``$($B)``, the `$($name)` bounds with respect to the parameters, in sparse coordinate format, `$($nnzname) × nbatch`.
        """
        function $coord(nlp::AbstractExtNLPModel)
            check_parametric(nlp)
            return $coord!(nlp, _alloc(nlp, $nnz(nlp), get_nbatch(nlp)))
        end

        @doc """
            JV = $($jprod)(nlp, V)

        Evaluate ``($($B))v``, the Jacobian-vector product of the `$($name)` bounds with respect to the parameters, at the columns of `V`.
        `V` is `npar × nbatch`, or `npar × d × nbatch` for `d` directions per instance.
        """
        function $jprod(nlp::AbstractExtNLPModel, V::_Directions)
            check_parametric(nlp)
            _check_directions(nlp, V, get_npar(nlp))
            return $jprod!(nlp, V, _alloc_product(nlp, V, $nrow(nlp)))
        end

        @doc """
            JV = $($jprod!)(nlp, V, JV)

        Evaluate ``($($B))v``, the Jacobian-vector product of the `$($name)` bounds with respect to the parameters, at the columns of `V` in place.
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

        Evaluate ``($($B))^Tv``, the transposed-Jacobian-vector product of the `$($name)` bounds with respect to the parameters, at the columns of `V`.
        `V` is `$($nrowname) × nbatch`, or `$($nrowname) × d × nbatch` for `d` directions per instance.
        """
        function $jtprod(nlp::AbstractExtNLPModel, V::_Directions)
            check_parametric(nlp)
            _check_directions(nlp, V, $nrow(nlp))
            return $jtprod!(nlp, V, _alloc_product(nlp, V, get_npar(nlp)))
        end

        @doc """
            JtV = $($jtprod!)(nlp, V, JtV)

        Evaluate ``($($B))^Tv``, the transposed-Jacobian-vector product of the `$($name)` bounds with respect to the parameters, at the columns of `V` in place.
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
