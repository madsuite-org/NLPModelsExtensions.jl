@testset "ExtNLPModel" begin
    single = VectorModel()
    nlp = ExtNLPModel(single)
    x, y = [1.5, -2.0], [0.5]
    X, Y = reshape(x, 2, 1), reshape(y, 1, 1)

    @test nlp isa AbstractExtNLPModel
    @test get_lin(nlp) == get_lin(single)
    @test get_jac_available(nlp) == get_jac_available(single)
    @test get_nbatch(nlp) == 1
    @test get_nvar(nlp) == 2
    @test get_ncon(nlp) == 1
    @test get_name(nlp) == "vector"
    @test get_x0(nlp) == reshape(get_x0(single), 2, 1)
    @test get_lcon(nlp) == reshape(get_lcon(single), 1, 1)
    @test get_nnzj(nlp) == get_nnzj(single)
    @test get_nnzh(nlp) == get_nnzh(single)
    for field in (:ifix, :ilow, :iupp, :irng, :ifree, :iinf, :jfix, :jlow, :jupp, :jrng, :jfree, :jinf,
            :nlvb, :nlvo, :nlvc, :nnzo, :lin_nnzj, :nln_nnzj, :variable_bounds_analysis, :constraint_bounds_analysis)
        @test getproperty(nlp.meta, field) == getproperty(single.meta, field)
    end

    @test obj(nlp, X) == [obj(single, x)]
    @test grad(nlp, X) == reshape(grad(single, x), 2, 1)
    @test cons(nlp, X) == reshape(cons(single, x), 1, 1)
    @test jac_structure(nlp) == jac_structure(single)
    @test jac_coord(nlp, X) == reshape(jac_coord(single, x), :, 1)
    @test hess_structure(nlp) == hess_structure(single)
    @test hess_coord(nlp, X, Y, [0.3]) == reshape(hess_coord(single, x, y; obj_weight = 0.3), :, 1)

    reset!(single)
    obj(nlp, X)
    @test neval_obj(nlp) == neval_obj(single) == 1
    @test occursin("nbatch: 1", sprint(show, nlp))

    v, w = [1.0, -1.0], [2.0]
    V3 = reshape([1.0, -1.0, 0.5, 2.0], 2, 2, 1)
    @test jprod(nlp, X, reshape(v, 2, 1)) ≈ reshape(jprod(single, x, v), 1, 1)
    @test jtprod(nlp, X, reshape(w, 1, 1)) ≈ reshape(jtprod(single, x, w), 2, 1)
    @test hprod(nlp, X, Y, reshape(v, 2, 1), [0.3]) ≈ reshape(hprod(single, x, y, v; obj_weight = 0.3), 2, 1)
    @test jprod(nlp, X, V3)[:, 2, 1] ≈ jprod(single, x, V3[:, 2, 1])
    reset!(single)
    jprod(nlp, X, V3)
    hprod(nlp, X, Y, V3, [1.0])
    @test neval_jprod(nlp) == neval_jprod_nln(nlp) == neval_hprod(nlp) == 1
    jprod(nlp, X, V3)
    @test neval_jprod(nlp) == neval_jprod_nln(nlp) == 2
    @test sum_counters(nlp) == sum_counters(single) == 3
    @test_throws DimensionError jac_structure!(nlp, zeros(Int, 3), zeros(Int, 3))
    @test_throws DimensionError hess_structure!(nlp, zeros(Int, 4), zeros(Int, 4))
    @test hprod(nlp, X, Y, V3, [1.0])[:, 2, 1] ≈ hprod(single, x, y, V3[:, 2, 1])
    @test_throws DimensionError obj!(nlp, zeros(2, 3), zeros(3))
    @test_throws DimensionError grad!(nlp, zeros(2, 3), zeros(2, 3))
    @test_throws ErrorException grad_par(nlp, X)

    bounded = ExtNLPModel(BoundModel())
    @test bound_constrained(bounded)
    @test size(jprod(bounded, zeros(2, 1), ones(2, 1))) == (0, 1)
    @test jtprod(bounded, zeros(2, 1), zeros(0, 1)) == zeros(2, 1)
    @test neval_jprod(bounded) == neval_jtprod(bounded) == 1
    get_x0(bounded) .= 3
    @test reset!(bounded) === bounded
    @test sum_counters(bounded) == 0 && get_x0(bounded.model) == [0.0, 0.0]

    p = ExtNLPModel(single; par_meta = ParametricNLPModelMeta(; npar = 3))
    @test get_npar(p) == 3

    # The wrapper shares the data of `model`.
    get_x0(nlp) .= 0
    @test get_x0(single) == [0.0, 0.0]
end
