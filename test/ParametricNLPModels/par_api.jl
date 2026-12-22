@testset "parametric" begin
    nlp = TestModel([2.0 4.0; 3.0 5.0])
    X = [1.5 0.5; -2.0 1.0]
    Y = [0.5 -1.0]
    σ = [1.0, 0.3]
    V = [1.0 -1.0; 2.0 0.5]
    W = [2.0 -1.0]
    cols(A) = eachindex(axes(A, 2))

    @test jac_par_structure(nlp) == ([1], [2])
    @test jac_par_coord(nlp, X) == [-3.0 0.5]
    @test jac_par_coord!(nlp, X, zeros(1, 2)) == [-3.0 0.5]
    JV = jprod_par(nlp, X, V)
    @test all(JV[:, k] ≈ Jθ(X[:, k]) * V[:, k] for k in cols(X))
    @test jprod_par!(nlp, X, V, zeros(1, 2)) ≈ JV
    @test jprod_par!(nlp, [1], [2], [-3.0 0.5], V, zeros(1, 2)) ≈ JV
    JtW = jtprod_par(nlp, X, W)
    @test all(JtW[:, k] ≈ Jθ(X[:, k])' * W[:, k] for k in cols(X))
    @test jtprod_par!(nlp, X, W, zeros(2, 2)) ≈ JtW
    @test jtprod_par!(nlp, [1], [2], [-3.0 0.5], W, zeros(2, 2)) ≈ JtW

    @test hess_par_structure(nlp) == ([1, 1, 2], [1, 2, 2])
    @test hess_par_coord(nlp, X, Y, σ) ≈ [3.0 0.3; -1.0 -1.0; 0.75 -0.5]
    @test hess_par_coord!(nlp, X, Y, σ, zeros(3, 2)) ≈ [3.0 0.3; -1.0 -1.0; 0.75 -0.5]
    HV = hprod_par(nlp, X, Y, V, σ)
    @test all(HV[:, k] ≈ Hxθ(X[:, k], Y[:, k], σ[k]) * V[:, k] for k in cols(X))
    @test hprod_par!(nlp, X, Y, V, σ, zeros(2, 2)) ≈ HV
    @test hprod_par!(nlp, [1, 1, 2], [1, 2, 2], hess_par_coord(nlp, X, Y, σ), V, zeros(2, 2)) ≈ HV
    HtV = htprod_par(nlp, X, Y, V, σ)
    @test all(HtV[:, k] ≈ Hxθ(X[:, k], Y[:, k], σ[k])' * V[:, k] for k in cols(X))
    @test htprod_par!(nlp, X, Y, V, σ, zeros(2, 2)) ≈ HtV
    @test htprod_par!(nlp, [1, 1, 2], [1, 2, 2], hess_par_coord(nlp, X, Y, σ), V, zeros(2, 2)) ≈ HtV

    @test grad_par(nlp, X) == [2.25 0.25; 0.0 0.0]
    @test grad_par!(nlp, X, zeros(2, 2)) == [2.25 0.25; 0.0 0.0]

    @test lvar_jac_par_structure(nlp) == ([1], [1])
    @test lvar_jac_par_coord(nlp) == [-1.0 -1.0]
    @test lvar_jprod_par(nlp, V) == [-1.0 1.0; 0.0 0.0]
    @test lvar_jprod_par!(nlp, V, zeros(2, 2)) == [-1.0 1.0; 0.0 0.0]
    @test lvar_jtprod_par(nlp, [2.0 3.0; 4.0 5.0]) == [-2.0 -3.0; 0.0 0.0]
    @test lvar_jtprod_par!(nlp, [2.0 3.0; 4.0 5.0], zeros(2, 2)) == [-2.0 -3.0; 0.0 0.0]
    @test lcon_jac_par_coord(nlp) == [1.0 1.0]
    @test lcon_jprod_par(nlp, V) == [2.0 0.5]
    @test lcon_jtprod_par(nlp, W) == [0.0 0.0; 2.0 -1.0]

    # uvar and ucon have no nonzeros, so the defaults apply
    @test uvar_jac_par_structure(nlp) == (Int[], Int[])
    @test size(uvar_jac_par_coord(nlp)) == (0, 2)
    @test uvar_jprod_par(nlp, V) == zeros(2, 2)
    @test ucon_jtprod_par(nlp, W) == zeros(2, 2)

    V3 = reshape(collect(1.0:12.0), 2, 3, 2)
    W3 = reshape(collect(1.0:6.0), 1, 3, 2)
    dirs = Iterators.product(1:3, cols(X))
    @test size(jprod_par(nlp, X, V3)) == (1, 3, 2)
    @test all(jprod_par(nlp, X, V3)[:, j, k] ≈ Jθ(X[:, k]) * V3[:, j, k] for (j, k) in dirs)
    @test all(jtprod_par(nlp, X, W3)[:, j, k] ≈ Jθ(X[:, k])' * W3[:, j, k] for (j, k) in dirs)
    @test all(hprod_par(nlp, X, Y, V3, σ)[:, j, k] ≈ Hxθ(X[:, k], Y[:, k], σ[k]) * V3[:, j, k] for (j, k) in dirs)
    @test all(htprod_par(nlp, X, Y, V3, σ)[:, j, k] ≈ Hxθ(X[:, k], Y[:, k], σ[k])' * V3[:, j, k] for (j, k) in dirs)
    @test jprod_par!(nlp, X, V3, zeros(1, 3, 2)) ≈ jprod_par(nlp, X, V3)
    @test all(lvar_jprod_par(nlp, V3)[:, j, :] == lvar_jprod_par(nlp, V3[:, j, :]) for j in 1:3)
    @test all(lcon_jtprod_par(nlp, W3)[:, j, :] == lcon_jtprod_par(nlp, W3[:, j, :]) for j in 1:3)
    @test size(jprod_par(nlp, X, zeros(2, 0, 2))) == (1, 0, 2)
    @test_throws DimensionError jprod_par(nlp, X, zeros(2, 3, 1))
    @test_throws DimensionError jprod_par!(nlp, X, V3, zeros(1, 2, 2))
    @test_throws DimensionError jprod_par!(nlp, X, V, zeros(1, 1, 2))
    @test_throws DimensionError lvar_jprod_par!(nlp, V3, zeros(2, 3, 1))
    @test_throws MethodError jprod_par(nlp, X, [1.0, 2.0])
    @test_throws MethodError grad_par!(nlp, X, zeros(2))

    @test get_npar(par_meta(nlp)) == 2
    @test get_npar(nlp) == 2
    @test get_nnzo_par(nlp) == 1
    @test get_nnzj_lvar_par(nlp) == 1
    @test get_nnzj_uvar_par(nlp) == 0
    @test get_jac_par_available(nlp)

    @test get_par(nlp) == [2.0 4.0; 3.0 5.0]
    set_par!(nlp, [4.0 6.0; 5.0 7.0])
    @test get_par(nlp) == [4.0 6.0; 5.0 7.0]
    @test get_lvar(nlp)[1, :] == [-4.0, -6.0]
    @test get_lcon(nlp) == [5.0 7.0]

    @test_throws DimensionError jac_par_coord(nlp, X[:, 1:1])
    @test_throws DimensionError hess_par_coord(nlp, X, Y, [1.0])
    @test_throws DimensionError jprod_par(nlp, X, ones(1, 2))
    @test_throws DimensionError htprod_par(nlp, X, Y, ones(1, 2), σ)
    @test_throws DimensionError jprod_par!(nlp, [1, 1], [2, 2], [-3.0 0.5], V, zeros(1, 2))
    @test_throws DimensionError lvar_jprod_par(nlp, ones(1, 2))
    @test_throws ErrorException ParametricNLPModelMeta(; npar = -1)
end

@testset "no parameters" begin
    nlp = DefaultModel(ExtNLPModelMeta(1, 2; ncon = 1), Counters())
    X = reshape([1.5, -2.0], 2, 1)
    Y = reshape([0.5], 1, 1)

    @test par_meta(nlp) == ParametricNLPModelMeta()
    @test get_npar(nlp) == 0
    @test size(get_par(nlp)) == (0, 1)
    @test set_par!(nlp, zeros(0, 1)) === nlp
    @test_throws NLPModelsExtensions.ParametricErrorMessage grad_par(nlp, X)
    @test_throws ErrorException jac_par_structure(nlp)
    @test_throws ErrorException jac_par_coord(nlp, X)
    @test_throws ErrorException jprod_par(nlp, X, zeros(0, 1))
    @test_throws ErrorException jprod_par(nlp, X, zeros(0, 2, 1))
    @test_throws ErrorException hess_par_structure(nlp)
    @test_throws ErrorException hess_par_coord(nlp, X, Y, [1.0])
    @test_throws ErrorException hprod_par(nlp, X, Y, zeros(0, 1), [1.0])
    @test_throws ErrorException lcon_jac_par_structure(nlp)
    @test_throws ErrorException lcon_jac_par_coord(nlp)

    # a model that declares parameters must implement them
    u = Undeclared()
    @test_throws ErrorException get_par(u)
    @test_throws ErrorException jac_par_structure(u)
    @test lvar_jac_par_structure(u) == (Int[], Int[])
    @test grad_par(u, X) == zeros(1, 1)
    @test lvar_jprod_par(u, ones(1, 1)) == zeros(2, 1)
end

@testset "bounds and set_par!" begin
    Θ = [2.0 4.0; 3.0 5.0]
    nlp = TestModel(copy(Θ))
    h = 0.5
    for i in 1:2
        L0, C0 = copy(get_lvar(nlp)), copy(get_lcon(nlp))
        set_par!(nlp, Θ .+ h .* (1:2 .== i))
        dL = ifelse.(isfinite.(L0), (get_lvar(nlp) .- L0) ./ h, 0.0)
        dC = (get_lcon(nlp) .- C0) ./ h
        set_par!(nlp, Θ)
        E = zeros(2, 2)
        E[i, :] .= 1
        @test lvar_jprod_par(nlp, E) ≈ dL
        @test lcon_jprod_par(nlp, E) ≈ dC
    end
    @test check_bound_pattern(nlp) === nothing
end

@testset "available defaults" begin
    flags = filter(field -> endswith(string(field), "_available"), fieldnames(ParametricNLPModelMeta))
    @test length(flags) == 7
    for flag in flags
        @test !getproperty(ParametricNLPModelMeta(), flag)
        @test getproperty(ParametricNLPModelMeta(; npar = 2), flag)
        @test !getproperty(ParametricNLPModelMeta(; npar = 2, flag => false), flag)
    end
end

@testset "unavailable" begin
    par_meta = ParametricNLPModelMeta(; npar = 2, grad_par_available = false, jac_par_available = false, hess_par_available = false)
    nlp = DefaultModel(ExtNLPModelMeta(2, 3; ncon = 1), par_meta, Counters())
    X, Y, σ, V = ones(3, 2), ones(1, 2), ones(2), ones(2, 2)
    @test_throws "does not implement grad_par!" grad_par(nlp, X)
    @test_throws "does not implement jac_par_structure!" jac_par_structure(nlp)
    @test_throws "does not implement jac_par_coord!" jac_par_coord(nlp, X)
    @test_throws "does not implement hess_par_structure!" hess_par_structure(nlp)
    @test_throws "does not implement hess_par_coord!" hess_par_coord(nlp, X, Y, σ)
    @test_throws "does not implement" jprod_par(nlp, X, V)
    @test_throws "does not implement" jtprod_par(nlp, X, Y)
    @test_throws "does not implement" hprod_par(nlp, X, Y, V, σ)
    @test_throws "does not implement" htprod_par(nlp, X, Y, X, σ)
end

@testset "zero counts" begin
    nlp = DefaultModel(ExtNLPModelMeta(2, 3; ncon = 1), ParametricNLPModelMeta(; npar = 2), Counters())
    X, Y, σ = ones(3, 2), ones(1, 2), ones(2)
    @test grad_par(nlp, X) == zeros(2, 2)
    @test jac_par_structure(nlp) == hess_par_structure(nlp) == lvar_jac_par_structure(nlp) == (Int[], Int[])
    @test size(jac_par_coord(nlp, X)) == size(hess_par_coord(nlp, X, Y, σ)) == size(lvar_jac_par_coord(nlp)) == (0, 2)

    @test_throws DimensionError grad_par!(nlp, X, zeros(5, 7))
    @test_throws DimensionError grad_par!(nlp, zeros(2, 2), zeros(2, 2))
    @test_throws DimensionError jac_par_structure!(nlp, [1], [1])
    @test_throws DimensionError jac_par_coord!(nlp, X, zeros(1, 2))
    @test_throws DimensionError hess_par_structure!(nlp, [1], [1])
    @test_throws DimensionError hess_par_coord!(nlp, X, Y, σ, zeros(1, 2))
    @test_throws DimensionError hess_par_coord!(nlp, X, Y, ones(3), zeros(0, 2))
    @test_throws DimensionError ucon_jac_par_structure!(nlp, [1], [1])
    @test_throws DimensionError ucon_jac_par_coord!(nlp, zeros(1, 2))
end
