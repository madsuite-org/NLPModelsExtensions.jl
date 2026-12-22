# f(x) = θ₁ x₁² + x₂ and c(x) = θ₂ x₁ x₂ with x₁ ≥ -θ₁ and c(x) ≥ θ₂, one column of Θ per instance
struct TestModel{T} <: AbstractExtNLPModel{T, Matrix{T}}
    meta::ExtNLPModelMeta{T, Matrix{T}}
    par_meta::ParametricNLPModelMeta
    counters::Counters
    Θ::Matrix{T}
end
function TestModel(Θ::Matrix)
    nbatch = size(Θ, 2)
    lvar = [-Θ[1:1, :]; fill(-Inf, 1, nbatch)]
    par_meta = ParametricNLPModelMeta(; npar = 2, nnzo_par = 1, nnzj_par = 1, nnzh_par = 3, nnzj_lvar_par = 1, nnzj_lcon_par = 1)
    meta = ExtNLPModelMeta(nbatch, 2; lvar, ncon = 1, lcon = Θ[2:2, :], nnzj = 2, nnzh = 2)
    return TestModel(meta, par_meta, Counters(), copy(Θ))
end

function NLPModelsExtensions.obj!(nlp::TestModel, X::AbstractMatrix, f::AbstractVector)
    increment!(nlp, :neval_obj)
    f .= nlp.Θ[1, :] .* X[1, :] .^ 2 .+ X[2, :]
    return f
end
function NLPModels.grad!(nlp::TestModel, X::AbstractMatrix, G::AbstractMatrix)
    G[1, :] .= 2 .* nlp.Θ[1, :] .* X[1, :]
    G[2, :] .= 1
    return G
end
function NLPModels.cons!(nlp::TestModel, X::AbstractMatrix, C::AbstractMatrix)
    increment!(nlp, :neval_cons)
    C[1, :] .= nlp.Θ[2, :] .* X[1, :] .* X[2, :]
    return C
end
function NLPModels.jac_structure!(nlp::TestModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    copyto!(rows, [1, 1])
    copyto!(cols, [1, 2])
    return rows, cols
end
function NLPModels.jac_coord!(nlp::TestModel, X::AbstractMatrix, vals::AbstractMatrix)
    increment!(nlp, :neval_jac)
    vals[1, :] .= nlp.Θ[2, :] .* X[2, :]
    vals[2, :] .= nlp.Θ[2, :] .* X[1, :]
    return vals
end
function NLPModels.hess_structure!(nlp::TestModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    copyto!(rows, [1, 2])
    copyto!(cols, [1, 1])
    return rows, cols
end
function NLPModels.hess_coord!(nlp::TestModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector, vals::AbstractMatrix)
    vals[1, :] .= 2 .* σ .* nlp.Θ[1, :]
    vals[2, :] .= Y[1, :] .* nlp.Θ[2, :]
    return vals
end

NLPModelsExtensions.get_par(nlp::TestModel) = nlp.Θ
function NLPModelsExtensions.set_par!(nlp::TestModel, Θ::AbstractMatrix)
    copyto!(nlp.Θ, Θ)
    nlp.meta.lvar[1, :] .= -Θ[1, :]
    nlp.meta.lcon[1, :] .= Θ[2, :]
    return nlp
end
function NLPModelsExtensions.grad_par!(nlp::TestModel, X::AbstractMatrix, G::AbstractMatrix)
    G[1, :] .= X[1, :] .^ 2
    G[2, :] .= 0
    return G
end
function NLPModelsExtensions.jac_par_structure!(nlp::TestModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    rows[1], cols[1] = 1, 2
    return rows, cols
end
function NLPModelsExtensions.jac_par_coord!(nlp::TestModel, X::AbstractMatrix, vals::AbstractMatrix)
    vals[1, :] .= X[1, :] .* X[2, :]
    return vals
end
function NLPModelsExtensions.hess_par_structure!(nlp::TestModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    copyto!(rows, [1, 1, 2])
    copyto!(cols, [1, 2, 2])
    return rows, cols
end
function NLPModelsExtensions.hess_par_coord!(nlp::TestModel, X::AbstractMatrix, Y::AbstractMatrix, σ::AbstractVector, vals::AbstractMatrix)
    vals[1, :] .= 2 .* σ .* X[1, :]
    vals[2, :] .= Y[1, :] .* X[2, :]
    vals[3, :] .= Y[1, :] .* X[1, :]
    return vals
end
function NLPModelsExtensions.lvar_jac_par_structure!(nlp::TestModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    rows[1], cols[1] = 1, 1
    return rows, cols
end
NLPModelsExtensions.lvar_jac_par_coord!(nlp::TestModel, vals::AbstractMatrix) = fill!(vals, -1)
function NLPModelsExtensions.lcon_jac_par_structure!(nlp::TestModel, rows::AbstractVector{T}, cols::AbstractVector{T}) where {T}
    rows[1], cols[1] = 1, 2
    return rows, cols
end
NLPModelsExtensions.lcon_jac_par_coord!(nlp::TestModel, vals::AbstractMatrix) = fill!(vals, 1)

# Dense references for one instance: ∂c/∂θ and ∂²L/∂x∂θ
Jθ(x) = [0 x[1] * x[2]]
Hxθ(x, y, σ) = [2σ * x[1] y[1] * x[2]; 0 y[1] * x[1]]

# TODO (REVIEW) Reads its fields from another meta, to test the methods on `AbstractExtNLPModelMeta`
struct TestMeta <: AbstractExtNLPModelMeta{Float64, Matrix{Float64}}
    inner::ExtNLPModelMeta{Float64, Matrix{Float64}}
end
Base.getproperty(meta::TestMeta, field::Symbol) = getproperty(getfield(meta, :inner), field)

# Implements nothing, with npar = 0, to test the defaults
struct DefaultModel <: AbstractExtNLPModel{Float64, Matrix{Float64}}
    meta::ExtNLPModelMeta{Float64, Matrix{Float64}}
    par_meta::ParametricNLPModelMeta
    counters::Counters
end
DefaultModel(meta::ExtNLPModelMeta, counters::Counters) = DefaultModel(meta, ParametricNLPModelMeta(), counters)

# Declares parameters without implementing them
struct Undeclared <: AbstractExtNLPModel{Float64, Matrix{Float64}}
    meta::ExtNLPModelMeta{Float64, Matrix{Float64}}
    par_meta::ParametricNLPModelMeta
    counters::Counters
end
Undeclared() = Undeclared(ExtNLPModelMeta(1, 2), ParametricNLPModelMeta(; npar = 1, nnzj_par = 1), Counters())

# TODO (REVIEW) Has a feature that changes the solution, to test `check_supported`
struct FeatureModel <: AbstractExtNLPModel{Float64, Matrix{Float64}}
    meta::ExtNLPModelMeta{Float64, Matrix{Float64}}
    par_meta::ParametricNLPModelMeta
    counters::Counters
end
NLPModelsExtensions._get_features(::FeatureModel) = (:feature,)
