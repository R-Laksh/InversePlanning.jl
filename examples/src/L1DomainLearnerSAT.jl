"""
    L1DomainLearnerSAT

SAT-style STRIPS domain learner inspired by Balyo et al. (2025),
https://arxiv.org/abs/2402.10726
"""
module L1DomainLearnerSAT

using PDDL

include("TransitionUtils.jl")
using .TransitionUtils

export ActionTrace, LearnedAction, LearnedDomain
export extract_trace, extract_traces
export learn_domain, to_pddl_string


struct ActionTrace
    action_name::Symbol
    pre_atoms::Set{Term}
    post_atoms::Set{Term}
    object_pool::Vector{Symbol}        # all objects in pre_state
    object_types::Dict{Symbol,Symbol}  # object name -> declared type
end

struct LearnedAction
    name::Symbol
    param_names::Vector{Symbol}
    param_types::Vector{Symbol}
    preconditions::Vector{Term}
    add_effects::Vector{Term}
    del_effects::Vector{Term}
    n_traces::Int
end

mutable struct LearnedDomain
    name::Symbol
    predicates::Set{Tuple{Symbol,Int}}
    actions::Dict{Symbol, LearnedAction}
    type_hierarchy::Dict{Symbol, Symbol}    # child -> parent
    pred_sigs::Dict{Symbol, Vector{Symbol}} # pred_name -> arg types
    all_types::Set{Symbol}
end

LearnedDomain(name::Symbol=:learned) = LearnedDomain(
    name, Set{Tuple{Symbol,Int}}(), Dict{Symbol,LearnedAction}(),
    Dict{Symbol,Symbol}(), Dict{Symbol,Vector{Symbol}}(), Set{Symbol}())


function extract_trace(domain, pre_state, post_state, action::Term)
    aname = action isa Compound ? action.name : Symbol(string(action))
    pre = Set(collect_state_terms(pre_state))
    post = Set(collect_state_terms(post_state))
    objs, otypes = _objects_and_types(pre_state)
    return ActionTrace(aname, pre, post, objs, otypes)
end

function extract_traces(domain, trajectory, actions::AbstractVector{<:Term})
    [extract_trace(domain, trajectory[i], trajectory[i+1], actions[i])
     for i in 1:length(actions)]
end

function _objects_and_types(state)
    names = Symbol[]
    types = Dict{Symbol,Symbol}()
    try
        for (k, v) in PDDL.get_objtypes(state)
            push!(names, k.name)
            types[k.name] = v
        end
    catch
    end
    sort!(names)
    return names, types
end

function extract_type_info(oracle_domain)
    type_hierarchy = Dict{Symbol,Symbol}()
    all_types = Set{Symbol}([:object])
    try
        tt = PDDL.get_typetree(oracle_domain)
        for (parent, children) in tt
            push!(all_types, parent)
            for c in children
                type_hierarchy[c] = parent
                push!(all_types, c)
            end
        end
    catch
    end
    pred_sigs = Dict{Symbol,Vector{Symbol}}()
    try
        for (pname, sig) in PDDL.get_predicates(oracle_domain)
            pred_sigs[pname] = Symbol[t for t in sig.argtypes]
            for t in sig.argtypes
                push!(all_types, t)
            end
        end
    catch
    end
    return type_hierarchy, pred_sigs, all_types
end

function _ancestors(t::Symbol, th::Dict{Symbol,Symbol})
    chain = Symbol[t]
    cur = t
    while haskey(th, cur)
        cur = th[cur]
        push!(chain, cur)
    end
    (:object in chain) || push!(chain, :object)
    return chain
end

function _depth(t::Symbol, th::Dict{Symbol,Symbol})
    length(_ancestors(t, th))
end

"""Is `s` a subtype of `t` (or equal)?"""
function _is_subtype(s::Symbol, t::Symbol, th::Dict{Symbol,Symbol})
    s == t && return true
    t == :object && return true
    return t in _ancestors(s, th)
end

function _most_specific_common_supertype(ts::AbstractVector{Symbol}, th::Dict{Symbol,Symbol})
    isempty(ts) && return :object
    common = reduce(intersect, (Set(_ancestors(t, th)) for t in ts))
    isempty(common) && return :object
    ordered = sort(collect(common); by=t -> _depth(t, th), rev=true)
    return ordered[1]
end


_atom_name(a::Term) = a isa Compound ? a.name : (a isa Const ? a.name : Symbol("?"))

function _atom_args(a::Term)
    a isa Compound && return Symbol[x.name for x in a.args if x isa Const]
    return Symbol[]
end

_param(i::Int) = Symbol("p$i")

"""
Return all possible lifted forms of `atom` under a parameter->object binding bind,
where bind[i] is the object bound to formal parameter p_i. 
"""
function _lift_all(atom::Term, bind::Vector{Symbol})
    atom isa Const && return Term[atom]
    atom isa Compound || return Term[]
    isempty(atom.args) && return Term[atom]

    choices = Vector{Vector{Int}}()
    for arg in atom.args
        if arg isa Const
            idxs = [i for i in eachindex(bind) if bind[i] == arg.name]
            isempty(idxs) && return Term[]
            push!(choices, idxs)
        elseif arg isa Var
            push!(choices, Int[]) # already lifted. keep as-is in the single lifted result.
        else
            return Term[]
        end
    end

    out = Dict{String,Term}()
    idx_vec = Vector{Int}(undef, length(choices))

    function rec(pos::Int)
        if pos > length(choices)
            new_args = Term[]
            for (j, arg) in enumerate(atom.args)
                if arg isa Const
                    push!(new_args, Var(_param(idx_vec[j])))
                else
                    push!(new_args, arg)
                end
            end
            t = Compound(atom.name, new_args)
            out[string(t)] = t
            return
        end
        if atom.args[pos] isa Var
            idx_vec[pos] = 0
            rec(pos + 1)
        else
            for i in choices[pos]
                idx_vec[pos] = i
                rec(pos + 1)
            end
        end
    end

    rec(1)
    return collect(values(out))
end

_term_key(t::Term) = string(t)


function _min_pars(transitions::Vector{ActionTrace})
    mp = 0
    for R in transitions
        changed = symdiff(R.pre_atoms, R.post_atoms)
        objs = Set{Symbol}()
        for a in changed
            for o in _atom_args(a)
                push!(objs, o)
            end
        end
        mp = max(mp, length(objs))
    end
    return mp
end

"""
Candidate parameter->object bindings bind for one transition.
bind[i] is the object bound to formal parameter p_i.
"""
function _candidate_bindings(R::ActionTrace, k::Int)
    changed = symdiff(R.pre_atoms, R.post_atoms)
    changed_objs = Set{Symbol}()
    for a in changed, o in _atom_args(a)
        push!(changed_objs, o)
    end
    length(changed_objs) > k && return Vector{Vector{Symbol}}()

    pool = isempty(R.object_pool) ? collect(changed_objs) : R.object_pool
    isempty(pool) && return Vector{Vector{Symbol}}()

    out = Vector{Vector{Symbol}}()
    bind = Vector{Symbol}(undef, k)

    function rec(pos::Int)
        if pos > k
            issubset(changed_objs, Set(bind)) || return
            push!(out, copy(bind))
            return
        end
        for o in pool
            bind[pos] = o
            rec(pos + 1)
        end
    end

    rec(1)
    return out
end

"""All possible lifted effect signatures induced on R by bind."""
function _all_effect_signatures(R::ActionTrace, bind::Vector{Symbol})
    add_ground = collect(setdiff(R.post_atoms, R.pre_atoms))
    del_ground = collect(setdiff(R.pre_atoms, R.post_atoms))

    add_opts = Vector{Vector{String}}()
    for a in add_ground
        ls = [_term_key(t) for t in _lift_all(a, bind)]
        isempty(ls) && return NamedTuple[]
        push!(add_opts, unique(ls))
    end

    del_opts = Vector{Vector{String}}()
    for a in del_ground
        ls = [_term_key(t) for t in _lift_all(a, bind)]
        isempty(ls) && return NamedTuple[]
        push!(del_opts, unique(ls))
    end

    sigs = NamedTuple[]
    chosen_add = String[]
    chosen_del = String[]

    function rec_del(i::Int)
        if i > length(del_opts)
            push!(sigs, (add=Set(chosen_add), del=Set(chosen_del)))
            return
        end
        for k in del_opts[i]
            push!(chosen_del, k)
            rec_del(i + 1)
            pop!(chosen_del)
        end
    end

    function rec_add(i::Int)
        if i > length(add_opts)
            rec_del(1)
            return
        end
        for k in add_opts[i]
            push!(chosen_add, k)
            rec_add(i + 1)
            pop!(chosen_add)
        end
    end

    rec_add(1)
    return sigs
end

"""
Enumerate lifted atoms expressible under bind and forbid any that would imply an
unobserved add/delete under this transition.
"""
function _lift_nonchange(R::ActionTrace, bind::Vector{Symbol},
                         pred_sigs::Dict{Symbol,Vector{Symbol}})
    add_ground = setdiff(R.post_atoms, R.pre_atoms)
    del_ground = setdiff(R.pre_atoms, R.post_atoms)

    forbid_add = Set{String}()
    forbid_del = Set{String}()
    k = length(bind)

    for (pname, argtypes) in pred_sigs
        r = length(argtypes)
        if r == 0
            grounded = Const(pname)
            lkey = _term_key(grounded)
            !(grounded in add_ground) && push!(forbid_add, lkey)
            !(grounded in del_ground) && push!(forbid_del, lkey)
            continue
        end
        idx = fill(1, r)
        while true
            lifted = Compound(pname, Term[Var(_param(i)) for i in idx])
            grounded = Compound(pname, Term[Const(bind[i]) for i in idx])
            lkey = _term_key(lifted)
            !(grounded in add_ground) && push!(forbid_add, lkey)
            !(grounded in del_ground) && push!(forbid_del, lkey)

            j = r
            while j >= 1 && idx[j] == k
                idx[j] = 1
                j -= 1
            end
            j == 0 && break
            idx[j] += 1
        end
    end
    return forbid_add, forbid_del
end

"""
Synthesise effects for one label and one arity k.
Returns `(add_keys, del_keys, binds)` or `nothing` if UNSAT.
"""
function _synthesise_with_k(transitions::Vector{ActionTrace}, k::Int,
                            pred_sigs::Dict{Symbol,Vector{Symbol}})
    n = length(transitions)
    cand_list = Vector{Vector{Any}}(undef, n)
    for i in 1:n
        R = transitions[i]
        cs = Any[]
        for bind in _candidate_bindings(R, k)
            fa, fd = _lift_nonchange(R, bind, pred_sigs)
            for sig in _all_effect_signatures(R, bind)
                push!(cs, (bind=bind, add=sig.add, del=sig.del, fa=fa, fd=fd))
            end
        end
        isempty(cs) && return nothing
        cand_list[i] = cs
    end

    chosen = Vector{Int}(undef, n)
    function backtrack(i::Int, add::Set{String}, del::Set{String})
        if i > n
            return (add, del, [cand_list[j][chosen[j]].bind for j in 1:n])
        end
        for (ci, c) in enumerate(cand_list[i])
            new_add = union(add, c.add)
            new_del = union(del, c.del)
            any(x -> x in new_add, c.fa) && continue
            any(x -> x in new_del, c.fd) && continue
            ok = true
            for j in 1:(i-1)
                pc = cand_list[j][chosen[j]]
                if any(x -> x in new_add, pc.fa) || any(x -> x in new_del, pc.fd)
                    ok = false
                    break
                end
            end
            ok || continue
            chosen[i] = ci
            r = backtrack(i + 1, new_add, new_del)
            r === nothing || return r
        end
        return nothing
    end
    return backtrack(1, Set{String}(), Set{String}())
end

"""
For a fixed effect schema, choose binds that maximise supported preconditions.
"""
function _maximise_preconds(transitions::Vector{ActionTrace}, k::Int,
                            add_keys::Set{String}, del_keys::Set{String},
                            pred_sigs::Dict{Symbol,Vector{Symbol}})
    eff_vars = Set{Symbol}()
    for k_ in union(add_keys, del_keys)
        for m in eachmatch(r"p(\d+)", k_)
            push!(eff_vars, Symbol("p" * m.captures[1]))
        end
    end

    per_R = Vector{Vector{Tuple{Vector{Symbol}, Set{String}}}}(undef, length(transitions))
    for i in eachindex(transitions)
        R = transitions[i]
        cs = Tuple{Vector{Symbol}, Set{String}}[]
        for bind in _candidate_bindings(R, k)
            fa, fd = _lift_nonchange(R, bind, pred_sigs)
            any(x -> x in add_keys, fa) && continue
            any(x -> x in del_keys, fd) && continue
            matched = false
            for sig in _all_effect_signatures(R, bind)
                if sig.add == add_keys && sig.del == del_keys
                    pre_keys, _ = _precondition_candidates_for_binding(R, bind)
                    push!(cs, (bind, pre_keys))
                    matched = true
                    break
                end
            end
            matched || continue
        end
        isempty(cs) && return nothing
        per_R[i] = cs
    end

    score_set = s -> count(k -> any(v -> v in eff_vars, _vars_of_string_key(k)), s)
    best_binds = nothing
    best_score = -1

    for (bind1, pre1) in per_R[1]
        cur = copy(pre1)
        picks = Vector{Vector{Symbol}}([bind1])
        for i in 2:length(per_R)
            best_local_score = -1
            best_local = per_R[i][1]
            for cand in per_R[i]
                inter = intersect(cur, cand[2])
                sc = score_set(inter)
                if sc > best_local_score
                    best_local_score = sc
                    best_local = cand
                end
            end
            push!(picks, best_local[1])
            cur = intersect(cur, best_local[2])
        end
        sc = score_set(cur)
        if sc > best_score
            best_score = sc
            best_binds = picks
        end
    end
    return best_binds
end

function _precondition_candidates_for_binding(R::ActionTrace, bind::Vector{Symbol})
    image = Set(bind)
    keys = Set{String}()
    key_to_term = Dict{String,Term}()
    for a in R.pre_atoms
        if a isa Const
            k = _term_key(a)
            push!(keys, k)
            key_to_term[k] = a
        elseif a isa Compound
            all(arg isa Const && (arg.name in image) for arg in a.args) || continue
            for la in _lift_all(a, bind)
                k = _term_key(la)
                push!(keys, k)
                key_to_term[k] = la
            end
        end
    end
    return keys, key_to_term
end

function _preconditions_from_bindings(transitions::Vector{ActionTrace},
                                      binds::Vector{Vector{Symbol}})
    lifted_pres = Vector{Set{String}}()
    key_to_term = Dict{String,Term}()
    for (R, bind) in zip(transitions, binds)
        keys, local_map = _precondition_candidates_for_binding(R, bind)
        push!(lifted_pres, keys)
        merge!(key_to_term, local_map)
    end
    isempty(lifted_pres) && return Term[]
    common = reduce(intersect, lifted_pres)
    return [key_to_term[k] for k in sort(collect(common))]
end


function _collect_vars!(out::Set{Symbol}, t::Term)
    if t isa Var
        push!(out, t.name)
    elseif t isa Compound
        for a in t.args
            _collect_vars!(out, a)
        end
    end
end

_vars_of(t::Term) = (s = Set{Symbol}(); _collect_vars!(s, t); s)

function _vars_of_string_key(k::String)
    s = Set{Symbol}()
    for m in eachmatch(r"p(\d+)", k)
        push!(s, Symbol("p" * m.captures[1]))
    end
    return s
end

function _rename_vars(t::Term, rename::Dict{Symbol,Symbol})
    if t isa Var
        return Var(get(rename, t.name, t.name))
    elseif t isa Compound
        return Compound(t.name, Term[_rename_vars(a, rename) for a in t.args])
    end
    return t
end

function _filter_connected_precs(precs::AbstractVector, adds::AbstractVector, dels::AbstractVector)
    effect_vars = Set{Symbol}()
    for t in Iterators.flatten((adds, dels))
        _collect_vars!(effect_vars, t)
    end
    isempty(effect_vars) && return precs
    pvars = [_vars_of(p) for p in precs]
    reach = copy(effect_vars)
    changed = true
    while changed
        changed = false
        for vs in pvars
            if !isdisjoint(vs, reach)
                for v in vs
                    if !(v in reach)
                        push!(reach, v)
                        changed = true
                    end
                end
            end
        end
    end
    return [p for (p, vs) in zip(precs, pvars) if isempty(vs) || !isdisjoint(vs, reach)]
end

function _infer_param_types(k::Int, transitions, binds, pre_terms, add_terms, del_terms,
                            pred_sigs, type_hierarchy)
    bound_types = [Symbol[] for _ in 1:k]
    for (R, bind) in zip(transitions, binds)
        for i in 1:min(k, length(bind))
            t = get(R.object_types, bind[i], :object)
            push!(bound_types[i], t)
        end
    end

    slot_constraints = [Symbol[] for _ in 1:k]
    for t in Iterators.flatten((pre_terms, add_terms, del_terms))
        t isa Compound || continue
        sig = get(pred_sigs, t.name, nothing)
        sig === nothing && continue
        for (i, arg) in enumerate(t.args)
            arg isa Var || continue
            idx = parse(Int, String(arg.name)[2:end])
            idx <= k || continue
            i <= length(sig) && push!(slot_constraints[idx], sig[i])
        end
    end

    out = Symbol[]
    for i in 1:k
        evidence = vcat(bound_types[i], slot_constraints[i])
        push!(out, _most_specific_common_supertype(evidence, type_hierarchy))
    end
    return out
end

function _synthesise_action(label::Symbol, transitions::Vector{ActionTrace},
                            pred_sigs::Dict{Symbol,Vector{Symbol}},
                            type_hierarchy::Dict{Symbol,Symbol};
                            max_extra_params::Int=2,
                            expand_hidden_params::Bool=true,
                            prune_disconnected_precs::Bool=true)
    min_k = max(1, _min_pars(transitions))
    max_k = min_k + max_extra_params

    first_k = nothing
    first_result = nothing
    for k in min_k:max_k
        r = _synthesise_with_k(transitions, k, pred_sigs)
        if r !== nothing
            first_k = k
            first_result = r
            break
        end
    end
    first_result === nothing && error("L1 synthesis failed for action label $label up to k=$max_k")

    result = first_result
    k_used = first_k

    if expand_hidden_params
        add_keys0, del_keys0, _ = first_result
        eff_vars = Set{Symbol}()
        for k_ in union(add_keys0, del_keys0)
            for m in eachmatch(r"p(\d+)", k_)
                push!(eff_vars, Symbol("p" * m.captures[1]))
            end
        end
        direct_score = function(binds_try)
            pres = _preconditions_from_bindings(transitions, binds_try)
            count(p -> !isdisjoint(_vars_of(p), eff_vars), pres)
        end
        best_pre_count = direct_score(first_result[3])
        for k in (first_k + 1):max_k
            binds_opt = _maximise_preconds(transitions, k, add_keys0, del_keys0, pred_sigs)
            binds_opt === nothing && break
            pc = direct_score(binds_opt)
            if pc > best_pre_count
                result = (add_keys0, del_keys0, binds_opt)
                k_used = k
                best_pre_count = pc
            else
                break
            end
        end
    end

    add_keys, del_keys, binds = result

    key_to_term = Dict{String,Term}()
    for (R, bind) in zip(transitions, binds)
        for a in setdiff(R.post_atoms, R.pre_atoms)
            for la in _lift_all(a, bind)
                key_to_term[_term_key(la)] = la
            end
        end
        for a in setdiff(R.pre_atoms, R.post_atoms)
            for la in _lift_all(a, bind)
                key_to_term[_term_key(la)] = la
            end
        end
        keys, local_map = _precondition_candidates_for_binding(R, bind)
        merge!(key_to_term, local_map)
    end

    add_terms = sort!([key_to_term[k] for k in add_keys]; by=string)
    del_terms = sort!([key_to_term[k] for k in del_keys]; by=string)
    pre_terms_raw = _preconditions_from_bindings(transitions, binds)
    pre_terms = prune_disconnected_precs ? _filter_connected_precs(pre_terms_raw, add_terms, del_terms) : pre_terms_raw

    used = Set{Symbol}()
    for t in Iterators.flatten((pre_terms, add_terms, del_terms))
        _collect_vars!(used, t)
    end
    used_idx = sort([parse(Int, String(v)[2:end]) for v in used if startswith(String(v), "p")])
    isempty(used_idx) && (used_idx = [1])

    rename = Dict{Symbol,Symbol}()
    for (new_i, old_i) in enumerate(used_idx)
        rename[_param(old_i)] = _param(new_i)
    end
    pre_terms = [_rename_vars(t, rename) for t in pre_terms]
    add_terms = [_rename_vars(t, rename) for t in add_terms]
    del_terms = [_rename_vars(t, rename) for t in del_terms]
    sort!(pre_terms; by=string)
    sort!(add_terms; by=string)
    sort!(del_terms; by=string)

    new_binds = Vector{Vector{Symbol}}()
    for bind in binds
        push!(new_binds, [bind[old_i] for old_i in used_idx])
    end
    binds = new_binds
    k_used = length(used_idx)

    param_names = [_param(i) for i in 1:k_used]
    param_types = _infer_param_types(k_used, transitions, binds, pre_terms, add_terms, del_terms,
                                     pred_sigs, type_hierarchy)

    return LearnedAction(label, param_names, param_types,
                         pre_terms, add_terms, del_terms, length(transitions))
end

function learn_domain(traces::Vector{ActionTrace}; name::Symbol=:learned,
                      oracle_domain=nothing,
                      max_extra_params::Int=2,
                      expand_hidden_params::Bool=true,
                      prune_disconnected_precs::Bool=true)
    domain = LearnedDomain(name)
    if oracle_domain !== nothing
        th, sigs, all_t = extract_type_info(oracle_domain)
        domain.type_hierarchy = th
        domain.pred_sigs = sigs
        domain.all_types = all_t
    end

    grouped = Dict{Symbol,Vector{ActionTrace}}()
    for tr in traces
        push!(get!(grouped, tr.action_name, ActionTrace[]), tr)
    end

    for (label, trs) in grouped
        la = _synthesise_action(label, trs, domain.pred_sigs, domain.type_hierarchy;
                                max_extra_params=max_extra_params,
                                expand_hidden_params=expand_hidden_params,
                                prune_disconnected_precs=prune_disconnected_precs)
        domain.actions[label] = la
        for t in Iterators.flatten((la.preconditions, la.add_effects, la.del_effects))
            if t isa Compound
                push!(domain.predicates, (t.name, length(t.args)))
            elseif t isa Const
                push!(domain.predicates, (t.name, 0))
            end
        end
    end
    return domain
end

function to_pddl_string(domain::LearnedDomain; typed::Bool=true)
    io = IOBuffer()
    println(io, "(define (domain $(domain.name))")
    println(io, typed ? "  (:requirements :strips :typing)" :
                        "  (:requirements :strips)")

    if typed && !isempty(domain.type_hierarchy)
        by_parent = Dict{Symbol,Vector{Symbol}}()
        for (child, parent) in domain.type_hierarchy
            push!(get!(by_parent, parent, Symbol[]), child)
        end
        print(io, "  (:types")
        for (parent, children) in sort!(collect(by_parent); by=first)
            print(io, " ", join(children, " "), " - ", parent)
        end
        println(io, ")")
    end

    if typed && !isempty(domain.pred_sigs)
        println(io, "  (:predicates")
        for (pname, argtypes) in sort!(collect(domain.pred_sigs); by=first)
            if isempty(argtypes)
                println(io, "    ($pname)")
            else
                parts = ["?v$i - $(argtypes[i])" for i in 1:length(argtypes)]
                println(io, "    ($pname ", join(parts, " "), ")")
            end
        end
        println(io, "  )")
    elseif !isempty(domain.predicates)
        println(io, "  (:predicates")
        for (pname, arity) in sort!(collect(domain.predicates); by=first)
            if arity == 0
                println(io, "    ($pname)")
            else
                println(io, "    ($pname ", join(["?v$i" for i in 1:arity], " "), ")")
            end
        end
        println(io, "  )")
    end

    for (aname, act) in sort!(collect(domain.actions); by=first)
        println(io, "  (:action $aname")
        params_str = typed ?
            join(["?$(p) - $(act.param_types[i])" for (i, p) in enumerate(act.param_names)], " ") :
            join(["?$(p)" for p in act.param_names], " ")
        println(io, "    :parameters ($params_str)")
        if isempty(act.preconditions)
            println(io, "    :precondition ()")
        elseif length(act.preconditions) == 1
            println(io, "    :precondition $(_term_to_pddl(act.preconditions[1]))")
        else
            pre_strs = [_term_to_pddl(t) for t in act.preconditions]
            println(io, "    :precondition (and $(join(pre_strs, " ")))")
        end
        effs = String[]
        for t in act.add_effects
            push!(effs, _term_to_pddl(t))
        end
        for t in act.del_effects
            push!(effs, "(not $(_term_to_pddl(t)))")
        end
        if isempty(effs)
            println(io, "    :effect ()")
        elseif length(effs) == 1
            println(io, "    :effect $(effs[1])")
        else
            println(io, "    :effect (and $(join(effs, " ")))")
        end
        println(io, "  )")
    end
    println(io, ")")
    return String(take!(io))
end

function _term_to_pddl(t::Term)
    if t isa Const
        return "($(t.name))"
    elseif t isa Var
        return "?$(t.name)"
    elseif t isa Compound
        isempty(t.args) && return "($(t.name))"
        args = join([_term_to_pddl(a) for a in t.args], " ")
        return "($(t.name) $args)"
    end
    return string(t)
end

end
