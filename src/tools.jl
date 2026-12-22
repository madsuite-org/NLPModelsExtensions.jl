export check_supported

"""
    has_bounds(nlp)
    has_bounds(meta)

Returns whether the problem has bounds on the variables.
"""
function has_bounds(meta::AbstractExtNLPModelMeta)
    if get_variable_bounds_analysis(meta)
        return length(get_ifree(meta)) < get_nvar(meta)
    else
        return !all(isinf, get_lvar(meta)) || !all(isinf, get_uvar(meta))
    end
end

"""
    bound_constrained(nlp)
    bound_constrained(meta)

Returns whether the problem has bounds on the variables and no other constraints.
"""
bound_constrained(meta::AbstractExtNLPModelMeta) = (get_ncon(meta) == 0) && has_bounds(meta)

"""
    unconstrained(nlp)
    unconstrained(meta)

Returns whether the problem is unconstrained.
"""
unconstrained(meta::AbstractExtNLPModelMeta) = (get_ncon(meta) == 0) && !has_bounds(meta)

"""
    linearly_constrained(nlp)
    linearly_constrained(meta)

Returns whether the problem's constraints are known to be all linear.
"""
linearly_constrained(meta::AbstractExtNLPModelMeta) = (get_ncon(meta) > 0) && (get_nlin(meta) == get_ncon(meta))

"""
    equality_constrained(nlp)
    equality_constrained(meta)

Returns whether the problem's constraints are all equalities.
Unconstrained problems return false.
"""
function equality_constrained(meta::AbstractExtNLPModelMeta)
    if get_constraint_bounds_analysis(meta)
        return (get_ncon(meta) > 0) && (length(get_jfix(meta)) == get_ncon(meta))
    else
        return (get_ncon(meta) > 0) && all(get_lcon(meta) .== get_ucon(meta))
    end
end

"""
    inequality_constrained(nlp)
    inequality_constrained(meta)

Returns whether the problem's constraints are all inequalities.
Unconstrained problems return false.
"""
function inequality_constrained(meta::AbstractExtNLPModelMeta)
    if get_constraint_bounds_analysis(meta)
        return (get_ncon(meta) > 0) && (length(get_jfix(meta)) == 0)
    else
        return (get_ncon(meta) > 0) && all(get_lcon(meta) .!= get_ucon(meta))
    end
end

"""
    has_equalities(nlp)
    has_equalities(meta)

Returns whether the problem has constraints and at least one of them is an equality.
Unconstrained problems return false.
"""
function has_equalities(meta::AbstractExtNLPModelMeta)
    if get_constraint_bounds_analysis(meta)
        return (get_ncon(meta) > 0) && (length(get_jfix(meta)) > 0)
    else
        return (get_ncon(meta) > 0) && !all(get_lcon(meta) .!= get_ucon(meta))
    end
end

"""
    has_inequalities(nlp)
    has_inequalities(meta)

Returns whether the problem has constraints and at least one of them is an inequality.
Unconstrained problems return false.
"""
function has_inequalities(meta::AbstractExtNLPModelMeta)
    if get_constraint_bounds_analysis(meta)
        return (get_ncon(meta) > 0) && (get_ncon(meta) > length(get_jfix(meta)))
    else
        return (get_ncon(meta) > 0) && !all(get_lcon(meta) .== get_ucon(meta))
    end
end

for meth in [
        :has_bounds,
        :bound_constrained,
        :unconstrained,
        :linearly_constrained,
        :equality_constrained,
        :inequality_constrained,
        :has_equalities,
        :has_inequalities,
    ]
    @eval $meth(nlp::AbstractExtNLPModel) = $meth(nlp.meta)
end

"""
    check_supported(nlp, supported::Symbol...)

Throw an error if `nlp` has a feature that changes the solution and is not in `supported`.
"""
function check_supported(nlp::AbstractExtNLPModel, supported::Symbol...)
    for feature in _get_features(nlp)
        feature in supported || error("Trying to solve a problem with $feature, but the solver does not support it.")
    end
end

_get_features(nlp::AbstractExtNLPModel) = ()
