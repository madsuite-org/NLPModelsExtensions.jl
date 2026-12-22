# Counters of `NLPModels` on batched models, one count per batch call.
NLPModels.get_counters(nlp::AbstractExtNLPModel) = nlp.counters

for counter in fieldnames(Counters)
    @eval NLPModels.$counter(nlp::AbstractExtNLPModel) = getproperty(NLPModels.get_counters(nlp), $(QuoteNode(counter)))
end

@inline NLPModels.increment!(nlp::AbstractExtNLPModel, s::Symbol) = NLPModels.increment!(nlp, Val(s))
for counter in fieldnames(Counters)
    @eval NLPModels.increment!(nlp::AbstractExtNLPModel, ::Val{$(QuoteNode(counter))}) =
        NLPModels.get_counters(nlp).$counter += 1
end

function NLPModels.decrement!(nlp::AbstractExtNLPModel, s::Symbol)
    counters = NLPModels.get_counters(nlp)
    setproperty!(counters, s, getproperty(counters, s) - 1)
    return counters
end

"""
    sum_counters(nlp)

Sum all counters of problem `nlp` except the `_lin` and `_nln` counters.
"""
function NLPModels.sum_counters(nlp::AbstractExtNLPModel)
    counters = NLPModels.get_counters(nlp)
    return sum(getproperty(counters, c) for c in fieldnames(Counters) if !endswith(string(c), r"_lin|_nln"))
end

function NLPModels.reset!(nlp::AbstractExtNLPModel)
    NLPModels.reset!(NLPModels.get_counters(nlp))
    NLPModels.reset_data!(nlp)
    return nlp
end

NLPModels.reset_data!(nlp::AbstractExtNLPModel) = nlp
