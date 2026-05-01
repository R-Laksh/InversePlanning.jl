module TransitionUtils

using PDDL

export collect_state_terms, state_diff, term_objects, distinct_objects,
       restrict_terms_to_objects, object_symbol, term_signature

"""
Collect ground atoms from a state-like object.
Supports PDDL states (where `keys(state)` are terms) and plain iterables of terms.
"""
function collect_state_terms(state)
    try
        return Term[term for term in keys(state) if term isa Term]
    catch
        return Term[term for term in state if term isa Term]
    end
end

function state_diff(before, after)
    b = Set(collect_state_terms(before))
    a = Set(collect_state_terms(after))
    added = sort!(collect(setdiff(a, b)); by=string)
    deleted = sort!(collect(setdiff(b, a)); by=string)
    return added, deleted
end

object_symbol(c::Const) = Symbol(string(c.name))
object_symbol(x) = Symbol(string(x))

function term_objects(term::Term)
    if term isa Compound
        return Const[arg for arg in term.args if arg isa Const]
    else
        return Const[]
    end
end

function distinct_objects(terms)
    seen = Dict{Symbol,Const}()
    for t in terms
        for obj in term_objects(t)
            seen[object_symbol(obj)] = obj
        end
    end
    return sort!(collect(values(seen)); by=x -> string(x.name))
end

function restrict_terms_to_objects(terms, allowed::Set{Symbol})
    out = Term[]
    for t in terms
        objs = term_objects(t)
        if all(object_symbol(o) in allowed for o in objs)
            push!(out, t)
        end
    end
    return sort!(out; by=string)
end

function term_signature(term::Term)
    if term isa Compound
        return (Symbol(term.name), length(term.args))
    else
        return (Symbol(string(term)), 0)
    end
end

end
