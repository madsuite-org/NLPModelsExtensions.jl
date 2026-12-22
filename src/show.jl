NLPModels.show_header(io::IO, nlp::AbstractExtNLPModel) = println(io, typeof(nlp))

function Base.show(io::IO, nlp::AbstractExtNLPModel)
    NLPModels.show_header(io, nlp)
    show(io, nlp.meta)
    show(io, par_meta(nlp))
    return show(io, NLPModels.get_counters(nlp))
end

function Base.show(io::IO, meta::AbstractExtNLPModelMeta)
    println(io, "  Problem name: ", get_name(meta))
    println(io, "  nbatch: ", get_nbatch(meta), "  nvar: ", get_nvar(meta), "  ncon: ", get_ncon(meta),
        "  nnzj: ", get_nnzj(meta), "  nnzh: ", get_nnzh(meta))
    _show_partitions(io, "variables:  ", get_ifree(meta), get_ilow(meta), get_iupp(meta), get_irng(meta), get_ifix(meta), get_iinf(meta))
    _show_partitions(io, "constraints:", get_jfree(meta), get_jlow(meta), get_jupp(meta), get_jrng(meta), get_jfix(meta), get_jinf(meta))
    return println(io)
end

function _show_partitions(io::IO, label::String, free, low, upp, rng, fix, inf)
    return println(io, "  ", label, "  free: ", length(free), "  lower: ", length(low), "  upper: ", length(upp),
        "  low/upp: ", length(rng), "  fixed: ", length(fix), "  infeas: ", length(inf))
end
