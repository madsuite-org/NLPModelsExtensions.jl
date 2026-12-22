export ParametricNLPModelMeta, par_meta

"""
    ParametricNLPModelMeta(; kwargs...)

Metadata for the derivatives with respect to the parameters. Counts are per instance: the
sparsity patterns are shared by the batch.

- `npar`: number of parameters per instance
- `nnzo_par`: number of nonzeros in ``∂f/∂θ``
- `nnzj_par`: number of nonzeros in ``∂c/∂θ``
- `nnzh_par`: number of nonzeros in ``∂²L/∂x∂θ``
- `nnzj_lvar_par`, `nnzj_uvar_par`, `nnzj_lcon_par`, `nnzj_ucon_par`: number of nonzeros in ``∂x^ℓ/∂θ``, ``∂x^u/∂θ``, ``∂c^ℓ/∂θ``, ``∂c^u/∂θ``
- `grad_par_available`, `jac_par_available`, `hess_par_available`, `jprod_par_available`, `jtprod_par_available`, `hprod_par_available`, `htprod_par_available`: whether the function is implemented
"""
struct ParametricNLPModelMeta
    npar::Int
    nnzo_par::Int
    nnzj_par::Int
    nnzh_par::Int
    nnzj_lvar_par::Int
    nnzj_uvar_par::Int
    nnzj_lcon_par::Int
    nnzj_ucon_par::Int
    grad_par_available::Bool
    jac_par_available::Bool
    hess_par_available::Bool
    jprod_par_available::Bool
    jtprod_par_available::Bool
    hprod_par_available::Bool
    htprod_par_available::Bool
end

function ParametricNLPModelMeta(;
        npar = 0, nnzo_par = 0, nnzj_par = 0, nnzh_par = 0,
        nnzj_lvar_par = 0, nnzj_uvar_par = 0, nnzj_lcon_par = 0, nnzj_ucon_par = 0,
        grad_par_available = npar > 0, jac_par_available = npar > 0, hess_par_available = npar > 0,
        jprod_par_available = npar > 0, jtprod_par_available = npar > 0,
        hprod_par_available = npar > 0, htprod_par_available = npar > 0,
    )
    dims = (npar, nnzo_par, nnzj_par, nnzh_par, nnzj_lvar_par, nnzj_uvar_par, nnzj_lcon_par, nnzj_ucon_par)
    if any(<(0), dims)
        error("Nonsensical dimensions")
    end
    return ParametricNLPModelMeta(
        dims..., grad_par_available, jac_par_available, hess_par_available,
        jprod_par_available, jtprod_par_available, hprod_par_available, htprod_par_available,
    )
end

"""
    par_meta(nlp)

Return the `par_meta` structure of `nlp`. Use this instead of `nlp.par_meta` to handle models that have internal models.
"""
par_meta(nlp::AbstractExtNLPModel) = nlp.par_meta

for field in fieldnames(ParametricNLPModelMeta)
    meth = Symbol("get_", field)
    @eval begin
        @doc """
            $($meth)(nlp)
            $($meth)(par_meta)

        Return the value `$($(QuoteNode(field)))` from `par_meta(nlp)`.
        """
        $meth(par_meta::ParametricNLPModelMeta) = getproperty(par_meta, $(QuoteNode(field)))
        $meth(nlp::AbstractExtNLPModel) = $meth(par_meta(nlp))
        export $meth
    end
end

const ParametricErrorMessage = "Trying to evaluate derivatives with respect to the parameters, but the problem does not have any."

function check_parametric(nlp)
    if get_npar(nlp) == 0
        throw(error(ParametricErrorMessage))
    end
end

function Base.show(io::IO, par_meta::ParametricNLPModelMeta)
    println(io, "  npar: ", par_meta.npar, "  nnzo_par: ", par_meta.nnzo_par, "  nnzj_par: ", par_meta.nnzj_par,
        "  nnzh_par: ", par_meta.nnzh_par)
    return println(io)
end
