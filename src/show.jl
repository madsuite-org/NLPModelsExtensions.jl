NLPModels.show_header(io::IO, nlp::AbstractExtNLPModel) = println(io, typeof(nlp))

function Base.show(io::IO, nlp::AbstractExtNLPModel)
    NLPModels.show_header(io, nlp)
    show(io, nlp.meta)
    show(io, par_meta(nlp))
    return show(io, NLPModels.get_counters(nlp))
end

function Base.show(io::IO, par_meta::ParametricNLPModelMeta)
    println(io, "  npar: ", par_meta.npar, "  nnzo_par: ", par_meta.nnzo_par, "  nnzj_par: ", par_meta.nnzj_par,
        "  nnzh_par: ", par_meta.nnzh_par)
    return println(io)
end

function Base.show(io::IO, meta::ExtNLPModelMeta)
    println(io, "  Problem name: ", meta.name)
    println(io, "  nbatch: ", meta.nbatch, "  nvar: ", meta.nvar, "  ncon: ", meta.ncon,
        "  nnzj: ", meta.nnzj, "  nnzh: ", meta.nnzh)
    _show_partitions(io, "variables:  ", meta.ifree, meta.ilow, meta.iupp, meta.irng, meta.ifix, meta.iinf)
    _show_partitions(io, "constraints:", meta.jfree, meta.jlow, meta.jupp, meta.jrng, meta.jfix, meta.jinf)
    return println(io)
end

function _show_partitions(io::IO, label::String, free, low, upp, rng, fix, inf)
    return println(io, "  ", label, "  free: ", length(free), "  lower: ", length(low), "  upper: ", length(upp),
        "  low/upp: ", length(rng), "  fixed: ", length(fix), "  infeas: ", length(inf))
end
