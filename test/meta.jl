@testset "ExtNLPModelMeta" begin
    meta = ExtNLPModelMeta(3, 2; ncon = 1)
    @test get_nbatch(meta) == 3
    @test get_nvar(meta) == 2
    @test !get_islp(meta) && get_sparse_jacobian(meta) && get_sparse_hessian(meta)
    @test get_name(meta) == "Generic"
    @test get_nvar(meta) == 2
    @test get_ncon(meta) == 1
    @test size(get_x0(meta)) == (2, 3)
    @test size(get_y0(meta)) == (1, 3)
    @test all(==(-Inf), get_lvar(meta)) && all(==(Inf), get_ucon(meta))
    @test get_nnzj(meta) == 2
    @test get_nnzh(meta) == 3
    @test get_minimize(meta)
    @test occursin("nbatch: 3", sprint(show, meta))
    @test get_lin(meta) == Int[] && get_nln(meta) == [1]
    @test get_nlin(meta) == 0 && get_nnln(meta) == 1
    @test get_grad_available(meta) && get_jac_available(meta)
    @test get_nnzo(meta) == 2 && get_nlvb(meta) == get_nlvo(meta) == get_nlvc(meta) == 2
    @test get_lin_nnzj(meta) == 0 && get_nln_nnzj(meta) == get_nnzj(meta)
    @test get_variable_bounds_analysis(meta) && get_constraint_bounds_analysis(meta)
    @test get_ifree(meta) == [1, 2] && get_jfree(meta) == [1]
    @test occursin("infeas: 0", sprint(show, meta))

    meta = ExtNLPModelMeta(3, 2; ncon = 3, lin = [3, 1])
    @test get_lin(meta) == [1, 3] && get_nln(meta) == [2]
    @test !get_jac_available(ExtNLPModelMeta(3, 2))

    @test_throws ErrorException ExtNLPModelMeta(3, 0)
    @test_throws ErrorException ExtNLPModelMeta(0, 2)
    @test_throws DimensionError ExtNLPModelMeta(3, 2; x0 = zeros(2, 2))
    @test_throws DimensionError ExtNLPModelMeta(3, 2; ncon = 1, lcon = zeros(2, 3))
    @test_throws ErrorException ExtNLPModelMeta(3, 2; ncon = 1, lin = [2])
    @test_throws ErrorException ExtNLPModelMeta(3, 2; ncon = 2, lin = [1, 1])
    @test_throws AssertionError ExtNLPModelMeta(3, 2; ncon = 1, lin_nnzj = 1, nln_nnzj = 2)
end

@testset "copy" begin
    meta = ExtNLPModelMeta(3, 2; x0 = ones(2, 3), lvar = zeros(2, 3), ncon = 2, ucon = ones(2, 3), nnzj = 3, lin_nnzj = 1,
        nnzh = 2, lin = [2], minimize = false, islp = true, name = "copy", hess_available = false)
    for source in (meta, TestMeta(meta))
        copied = ExtNLPModelMeta(source)
        @test all(getproperty(copied, field) == getproperty(meta, field) for field in fieldnames(ExtNLPModelMeta))
    end

    modif = (; x0 = fill(2.0, 2, 3), lvar = fill(-Inf, 2, 3), nlvb = 1, name = "modified", minimize = true)
    changed = ExtNLPModelMeta(meta; modif...)
    @test all(getproperty(changed, field) == value for (field, value) in pairs(modif))
    @test get_ifree(changed) == [1, 2] && isempty(get_ilow(changed))
    @test all(getproperty(changed, field) == getproperty(meta, field)
        for field in fieldnames(ExtNLPModelMeta) if !haskey(modif, field) && !(field in (:ifree, :ilow)))
    @test get_name(meta) == "copy" && get_ilow(meta) == [1, 2]

    @test_throws DimensionError ExtNLPModelMeta(meta; nbatch = 2)
    @test_throws ArgumentError ExtNLPModelMeta(meta; lvar = [0.0 0.0 -Inf; 0.0 0.0 0.0])
end

@testset "AbstractExtNLPModelMeta" begin
    inner = ExtNLPModelMeta(3, 2; lvar = zeros(2, 3), ncon = 1, lcon = zeros(1, 3), ucon = zeros(1, 3))
    meta = TestMeta(inner)
    @test ExtNLPModelMeta{Float64, Matrix{Float64}} <: AbstractExtNLPModelMeta{Float64, Matrix{Float64}}
    @test !(AbstractExtNLPModelMeta <: AbstractNLPModelMeta)
    @test get_nbatch(meta) == 3 && get_nvar(meta) == 2 && get_lvar(meta) == zeros(2, 3)
    for query in (has_bounds, bound_constrained, unconstrained, linearly_constrained,
            equality_constrained, inequality_constrained, has_equalities, has_inequalities)
        @test query(meta) == query(inner)
    end
    @test check_bound_pattern(meta) === nothing
    @test sprint(show, meta) == sprint(show, inner)
end

@testset "bound partitions" begin
    # rows: fix, low, upp, rng, free, inf, fix and low (L = U = Inf)
    lvar = [1.0 2.0; 0.0 3.0; -Inf -Inf; 0.0 -1.0; -Inf -Inf; 2.0 5.0; Inf Inf]
    uvar = [1.0 2.0; Inf Inf; 1.0 5.0; 1.0 4.0; Inf Inf; 1.0 0.0; Inf Inf]
    lcon = [0.0 1.0; 0.0 1.0; 3.0 4.0; -Inf -Inf]
    ucon = [0.0 1.0; Inf Inf; 1.0 2.0; 2.0 2.0]
    meta = ExtNLPModelMeta(2, 7; lvar, uvar, ncon = 4, lcon, ucon)
    for k in 1:2
        ref = NLPModelMeta(7; lvar = lvar[:, k], uvar = uvar[:, k], ncon = 4, lcon = lcon[:, k], ucon = ucon[:, k])
        for field in (:ifix, :ilow, :iupp, :irng, :ifree, :iinf, :jfix, :jlow, :jupp, :jrng, :jfree, :jinf)
            @test getproperty(meta, field) == getproperty(ref, field)
        end
    end
    @test get_ifix(meta) == [1, 7] && get_ilow(meta) == [2, 7] && get_iinf(meta) == [6]
    @test get_jfix(meta) == [1] && get_jinf(meta) == [3]

    meta = ExtNLPModelMeta(2, 2; lvar = zeros(2, 2), ncon = 1, lcon = zeros(1, 2), ucon = zeros(1, 2),
        variable_bounds_analysis = false, constraint_bounds_analysis = false)
    @test isempty(get_ifix(meta)) && isempty(get_ilow(meta)) && isempty(get_jfix(meta))
    @test has_bounds(meta) && equality_constrained(meta) && !has_inequalities(meta)
    @test_throws ArgumentError ExtNLPModelMeta(2, 2; lvar = [0.0 0.0; 0.0 -Inf], variable_bounds_analysis = false)
end

@testset "check_bound_pattern" begin
    lvar = [0.0 1.0 -2.0; -Inf -Inf -Inf]
    uvar = [5.0 8.0 2.0; 1.0 3.0 4.0]
    meta = ExtNLPModelMeta(3, 2; lvar, uvar, ncon = 1, lcon = [0.0 1.0 2.0], ucon = [0.0 1.0 2.0])
    @test check_bound_pattern(meta) === nothing

    # finite in one instance, infinite in another
    @test_throws ArgumentError ExtNLPModelMeta(3, 2; lvar = [0.0 1.0 -Inf; -Inf -Inf -Inf])
    # fixed in one instance, a range in another
    @test_throws ArgumentError ExtNLPModelMeta(3, 2; lvar, uvar = [5.0 1.0 2.0; 1.0 3.0 4.0])
    # equality in one instance, inequality in another
    @test_throws ArgumentError ExtNLPModelMeta(3, 2; ncon = 1, lcon = [0.0 1.0 2.0], ucon = [0.0 1.0 7.0])
    # infeasible in one instance, a range in another
    @test_throws ArgumentError ExtNLPModelMeta(2, 1; lvar = [2.0 0.0], uvar = [1.0 1.0])
    # -Inf in one instance, +Inf in another
    @test_throws ArgumentError ExtNLPModelMeta(2, 1; lvar = [-Inf Inf])
    # NaN in one instance
    @test_throws ArgumentError ExtNLPModelMeta(2, 1; lvar = [0.0 NaN], uvar = [1.0 1.0])

    # range in every instance when built, then an equality in every instance
    for nbatch in (1, 3)
        meta = ExtNLPModelMeta(nbatch, 1; ncon = 1, lcon = zeros(1, nbatch), ucon = ones(1, nbatch))
        @test check_bound_pattern(meta) === nothing
        get_lcon(meta) .= 0.5
        @test check_bound_pattern(meta) === nothing
        get_lcon(meta) .= 1
        @test_throws ArgumentError check_bound_pattern(meta)
        meta = ExtNLPModelMeta(nbatch, 1)
        get_lvar(meta) .= 0
        @test_throws ArgumentError check_bound_pattern(meta)
    end
end
