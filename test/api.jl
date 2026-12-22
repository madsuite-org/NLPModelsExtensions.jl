@testset "root" begin
    @test !(AbstractExtNLPModel <: AbstractNLPModel)
    @test TestModel([2.0; 3.0;;]) isa AbstractExtNLPModel

    b = DefaultModel(ExtNLPModelMeta(3, 2), Counters())
    @test !(b isa AbstractNLPModel)
    @test get_nbatch(b) == 3
    @test get_npar(b) == 0
    @test_throws MethodError jac_op(b, zeros(2, 3))
end

@testset "AbstractExtNLPModel" begin
    Θ = [2.0 4.0 1.0; 3.0 5.0 -1.0]
    X = [1.5 0.5 -1.0; -2.0 1.0 2.0]
    Y = [0.5 -1.0 2.0]
    σ = [1.0, 0.3, 0.0]
    nlp = TestModel(Θ)

    @test get_nbatch(nlp) == 3
    @test get_nvar(nlp) == 2
    @test get_ncon(nlp) == 1
    @test get_lvar(nlp) == [-2.0 -4.0 -1.0; -Inf -Inf -Inf]
    @test get_lcon(nlp) == [3.0 5.0 -1.0]

    @test obj(nlp, X) ≈ [2.5, 2.0, 3.0]
    @test grad(nlp, X) ≈ [6.0 4.0 -2.0; 1.0 1.0 1.0]
    @test cons(nlp, X) ≈ [-9.0 2.5 2.0]
    @test jac_structure(nlp) == ([1, 1], [1, 2])
    @test jac_coord(nlp, X) ≈ [-6.0 5.0 -2.0; 4.5 2.5 1.0]
    @test hess_structure(nlp) == ([1, 2], [1, 1])
    @test hess_coord(nlp, X, Y, σ) ≈ [4.0 2.4 0.0; 1.5 -5.0 -2.0]

    reset!(nlp)
    obj(nlp, X)
    cons(nlp, X)
    jac_coord(nlp, X)
    @test neval_obj(nlp) == 1
    @test sum_counters(nlp) == 3
    decrement!(nlp, :neval_obj)
    @test neval_obj(nlp) == 0
    @test occursin("nbatch: 3", sprint(show, nlp))
    @test occursin("Counters", sprint(show, nlp))
    @test check_bound_pattern(nlp) === nothing

    @test_throws DimensionError obj(nlp, X[:, 1:2])
    @test_throws DimensionError grad(nlp, X')
    @test_throws DimensionError hess_coord(nlp, X, [Y; Y], σ)
    @test_throws DimensionError hess_coord(nlp, X, Y, [1.0])
end

@testset "products" begin
    Θ = [2.0 4.0 1.0; 3.0 5.0 -1.0]
    X = [1.5 0.5 -1.0; -2.0 1.0 2.0]
    Y = [0.5 -1.0 2.0]
    σ = [1.0, 0.3, 0.0]
    nlp = TestModel(Θ)
    J(k) = Θ[2, k] * [X[2, k] X[1, k]]
    H(k, σk) = [2σk * Θ[1, k] Y[1, k] * Θ[2, k]; Y[1, k] * Θ[2, k] 0]
    V = [1.0 -1.0 2.0; 0.5 2.0 -1.0]
    W = [2.0 -1.0 0.5]
    V3 = reshape(collect(1.0:12.0), 2, 2, 3)
    dirs = Iterators.product(1:2, 1:3)

    @test all(jprod(nlp, X, V)[:, k] ≈ J(k) * V[:, k] for k in 1:3)
    @test all(jtprod(nlp, X, W)[:, k] ≈ J(k)' * W[:, k] for k in 1:3)
    @test all(hprod(nlp, X, Y, V, σ)[:, k] ≈ H(k, σ[k]) * V[:, k] for k in 1:3)
    @test all(jprod(nlp, X, V3)[:, j, k] ≈ J(k) * V3[:, j, k] for (j, k) in dirs)
    @test all(hprod(nlp, X, Y, V3, σ)[:, j, k] ≈ H(k, σ[k]) * V3[:, j, k] for (j, k) in dirs)
    @test size(jtprod(nlp, X, zeros(1, 0, 3))) == (2, 0, 3)
    @test hess_coord(nlp, X, σ) ≈ [4.0 2.4 0.0; 0.0 0.0 0.0]
    @test hprod(nlp, X, V, σ) ≈ hprod(nlp, X, zero(Y), V, σ)

    reset!(nlp)
    jprod(nlp, X, V3)
    @test neval_jprod(nlp) == 1
    hprod(nlp, X, Y, V, σ)
    @test neval_hprod(nlp) == 1

    @test_throws DimensionError jprod(nlp, X, V3[:, :, 1:2])
    @test_throws DimensionError jprod!(nlp, X, V, zeros(2, 3))
    @test_throws DimensionError hprod!(nlp, X, Y, V3, σ, zeros(2, 3))
    @test_throws MethodError jprod(nlp, X, [1.0, 2.0])
end

@testset "check_supported" begin
    nlp = TestModel([2.0 4.0 1.0; 3.0 5.0 -1.0])
    @test check_supported(nlp) === nothing
    @test check_supported(nlp, :feature) === nothing

    nlp = FeatureModel(ExtNLPModelMeta(3, 2), ParametricNLPModelMeta(), Counters())
    @test_throws "Trying to solve a problem with feature" check_supported(nlp)
    @test_throws ErrorException check_supported(nlp, :other)
    @test check_supported(nlp, :other, :feature) === nothing
end

@testset "unconstrained" begin
    free = DefaultModel(ExtNLPModelMeta(3, 2), Counters())
    bounded = DefaultModel(ExtNLPModelMeta(3, 2; lvar = zeros(2, 3)), Counters())
    X = ones(2, 3)

    @test unconstrained(free) && !has_bounds(free)
    @test bound_constrained(bounded) && !unconstrained(bounded)
    @test_throws NLPModelsExtensions.UnconstrainedErrorMessage cons(free, X)
    @test_throws ErrorException jac_structure(free)
    @test_throws ErrorException jprod(free, X, ones(2, 3))
    @test_throws ErrorException hess_coord(free, X, zeros(0, 3), ones(3))
    @test_throws DimensionError hess_coord!(free, X, ones(2), zeros(3, 3))
    @test_throws DimensionError hprod!(free, X, X, ones(2), zeros(2, 3))

    nlp = TestModel([2.0 4.0 1.0; 3.0 5.0 -1.0])
    @test !unconstrained(nlp) && has_bounds(nlp) && has_inequalities(nlp) && !has_equalities(nlp)
    @test inequality_constrained(nlp) && !equality_constrained(nlp) && !linearly_constrained(nlp)
end
