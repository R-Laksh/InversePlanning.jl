module DomainComparison

using PDDL

export compare_domains, extract_oracle_schemas, action_comparison, print_comparison

"""Canonical string representation of a Term (matches L1DomainLearner._term_key)."""
_term_key(t::Term) = string(t)


"""
Flatten a PDDL.jl Term formula into a set of positive atoms.
"""
function _flatten_precond(term::Term, subst::Dict{Symbol,Var})
    atoms = Set{Term}()
    _walk_precond!(atoms, term, subst)
    return atoms
end

function _walk_precond!(atoms::Set{Term}, term::Term, subst::Dict{Symbol,Var})
    if term isa Compound
        if term.name == :and
            for child in term.args
                _walk_precond!(atoms, child, subst)
            end
        elseif term.name == :not
            return # L1 only learns positive STRIPS
        elseif term.name in (:(==), :!=, :(=))
            return # skip equality constraints
        else
            lifted = _substitute(term, subst)
            if lifted !== nothing
                push!(atoms, lifted)
            end
        end
    elseif term isa Const
        # Zero-arity predicate
        push!(atoms, term)
    end
end

"""
Flatten a PDDL.jl effect Term into add and delete effect sets.
"""
function _flatten_effect(term::Term, subst::Dict{Symbol,Var})
    add_effs = Set{Term}()
    del_effs = Set{Term}()
    _walk_effect!(add_effs, del_effs, term, subst)
    return add_effs, del_effs
end

function _walk_effect!(adds::Set{Term}, dels::Set{Term}, term::Term, subst::Dict{Symbol,Var})
    if term isa Compound
        if term.name == :and
            for child in term.args
                _walk_effect!(adds, dels, child, subst)
            end
        elseif term.name == :not && length(term.args) == 1
            inner = term.args[1]
            if inner isa Compound && inner.name in (:(==), :!=, :(=))
                return  # skip equality
            end
            lifted = _substitute(inner, subst)
            if lifted !== nothing
                push!(dels, lifted)
            end
        elseif term.name in (:(==), :!=, :(=))
            return
        elseif term.name == :when || term.name == :forall
            return  # skip conditional/universal effects (ADL, not STRIPS)
        elseif term.name == :assign || term.name == :increase || term.name == :decrease
            return  # skip numeric effects
        else
            lifted = _substitute(term, subst)
            if lifted !== nothing
                push!(adds, lifted)
            end
        end
    elseif term isa Const
        push!(adds, term)
    end
end

"""
Substitute variables in a term using the parameter mapping.
"""
function _substitute(term::Term, subst::Dict{Symbol,Var})
    if term isa Const
        return term
    elseif term isa Var
        return get(subst, term.name, nothing)
    elseif term isa Compound
        if isempty(term.args)
            return term
        end
        new_args = Term[]
        for arg in term.args
            if arg isa Var
                v = get(subst, arg.name, nothing)
                if v === nothing
                    return nothing
                end
                push!(new_args, v)
            elseif arg isa Const
                push!(new_args, arg)
            else
                s = _substitute(arg, subst)
                if s === nothing
                    return nothing
                end
                push!(new_args, s)
            end
        end
        return Compound(term.name, new_args)
    end
    return nothing
end

"""
    OracleSchema

Normalized oracle action schema with positional variable names (p1, p2, ...).
"""
struct OracleSchema
    name::Symbol
    n_params::Int
    preconditions::Set{String}
    add_effects::Set{String}
    del_effects::Set{String}
end

"""
    extract_oracle_schemas(domain) -> Dict{Symbol, OracleSchema}

Extract action schemas from a PDDL.jl domain, normalised to L1's
positional variable naming convention (p1, p2, ...).
"""
function extract_oracle_schemas(domain)
    schemas = Dict{Symbol, OracleSchema}()
    actions = PDDL.get_actions(domain)

    for (aname, action) in actions
        args = PDDL.get_argvars(action)
        precond = PDDL.get_precond(action)
        effect = PDDL.get_effect(action)

        subst = Dict{Symbol, Var}() # sub oracle Var names -> positional Var names
        for (i, arg) in enumerate(args)
            subst[arg.name] = Var(Symbol("p$i"))
        end

        pre_atoms = _flatten_precond(precond, subst)
        add_atoms, del_atoms = _flatten_effect(effect, subst)

        schemas[aname] = OracleSchema(
            aname,
            length(args),
            Set(_term_key(t) for t in pre_atoms),
            Set(_term_key(t) for t in add_atoms),
            Set(_term_key(t) for t in del_atoms),
        )
    end

    return schemas
end


"""
    action_comparison(learned, oracle::OracleSchema)

Compare a single learned action against its oracle schema.
`learned` must have `.preconditions`, `.add_effects`, `.del_effects` fields.
Returns a Dict with precision, recall, F1 for preconditions and effects.
"""
function action_comparison(learned, oracle::OracleSchema)
    learned_pre = Set(_term_key(t) for t in learned.preconditions)
    learned_add = Set(_term_key(t) for t in learned.add_effects)
    learned_del = Set(_term_key(t) for t in learned.del_effects)

    pre_p, pre_r, pre_f = _prf(learned_pre, oracle.preconditions)
    add_p, add_r, add_f = _prf(learned_add, oracle.add_effects)
    del_p, del_r, del_f = _prf(learned_del, oracle.del_effects)

    # combined effect metrics
    learned_eff = union(learned_add, learned_del)
    oracle_eff = union(oracle.add_effects, oracle.del_effects)
    eff_p, eff_r, eff_f = _prf(learned_eff, oracle_eff)

    return Dict(
        :pre_precision => pre_p, :pre_recall => pre_r, :pre_f1 => pre_f,
        :add_precision => add_p, :add_recall => add_r, :add_f1 => add_f,
        :del_precision => del_p, :del_recall => del_r, :del_f1 => del_f,
        :eff_precision => eff_p, :eff_recall => eff_r, :eff_f1 => eff_f,
    )
end

function _prf(predicted::Set{String}, ground_truth::Set{String})
    if isempty(predicted) && isempty(ground_truth)
        return (1.0, 1.0, 1.0)
    end
    tp = length(intersect(predicted, ground_truth))
    p = isempty(predicted) ? 0.0 : tp / length(predicted)
    r = isempty(ground_truth) ? 0.0 : tp / length(ground_truth)
    f = (p + r) > 0 ? 2 * p * r / (p + r) : 0.0
    return (p, r, f)
end

"""
    compare_domains(learned, oracle_domain) -> Dict

Compare a learned domain against an oracle PDDL domain.
`learned` must have `.actions` (Dict{Symbol,_}) and `.predicates` (Set of (Symbol,Int) tuples).
Returns per-action and aggregate metrics.
"""
function compare_domains(learned, oracle_domain)
    oracle_schemas = extract_oracle_schemas(oracle_domain)

    n_oracle = length(oracle_schemas)
    n_learned = length(learned.actions)
    matched = 0

    pre_ps = Float64[]; pre_rs = Float64[]; pre_fs = Float64[]
    eff_ps = Float64[]; eff_rs = Float64[]; eff_fs = Float64[]

    per_action = Dict{Symbol, Dict}()

    for (aname, oracle_schema) in oracle_schemas
        if haskey(learned.actions, aname)
            matched += 1
            la = learned.actions[aname]
            m = action_comparison(la, oracle_schema)
            per_action[aname] = m

            push!(pre_ps, m[:pre_precision]); push!(pre_rs, m[:pre_recall]); push!(pre_fs, m[:pre_f1])
            push!(eff_ps, m[:eff_precision]); push!(eff_rs, m[:eff_recall]); push!(eff_fs, m[:eff_f1])
        else
            per_action[aname] = Dict(:pre_precision => 0.0, :pre_recall => 0.0, :pre_f1 => 0.0,
                                     :eff_precision => 0.0, :eff_recall => 0.0, :eff_f1 => 0.0)
            push!(pre_ps, 0.0); push!(pre_rs, 0.0); push!(pre_fs, 0.0)
            push!(eff_ps, 0.0); push!(eff_rs, 0.0); push!(eff_fs, 0.0)
        end
    end

    action_coverage = n_oracle > 0 ? matched / n_oracle : 0.0

    oracle_pred_names = Set(k for (_, schema) in oracle_schemas
        for k in _pred_names_from_strings(schema.preconditions ∪ schema.add_effects ∪ schema.del_effects))
    learned_pred_names = Set(pname for (pname, _) in learned.predicates)
    pred_coverage = isempty(oracle_pred_names) ? 1.0 :
        length(oracle_pred_names ∩ learned_pred_names) / length(oracle_pred_names)

    return Dict(
        :action_coverage   => action_coverage,
        :predicate_coverage => pred_coverage,
        :pre_precision     => _safe_mean(pre_ps),
        :pre_recall        => _safe_mean(pre_rs),
        :pre_f1            => _safe_mean(pre_fs),
        :eff_precision     => _safe_mean(eff_ps),
        :eff_recall        => _safe_mean(eff_rs),
        :eff_f1            => _safe_mean(eff_fs),
        :per_action        => per_action,
        :n_oracle_actions  => n_oracle,
        :n_learned_actions => n_learned,
    )
end

function _safe_mean(v)
    isempty(v) ? 0.0 : sum(v) / length(v)
end

function _pred_names_from_strings(str_set::Set{String})
    names = Set{Symbol}()
    for s in str_set
        m = match(r"^([a-zA-Z_][a-zA-Z0-9_\-]*)", s)
        if m !== nothing
            push!(names, Symbol(m.captures[1]))
        end
    end
    return names
end

"""
    print_comparison(learned, oracle_domain; verbose=true)

Print a human-readable comparison report.
"""
function print_comparison(learned, oracle_domain; verbose=true)
    m = compare_domains(learned, oracle_domain)
    oracle_schemas = extract_oracle_schemas(oracle_domain)

    println("=== Domain Comparison ===")
    println("Action coverage: $(m[:action_coverage]) ($(Int(m[:action_coverage] * m[:n_oracle_actions]))/$(m[:n_oracle_actions]))")
    println("Predicate coverage: $(round(m[:predicate_coverage]; digits=3))")
    println()
    println("Macro-averaged metrics:")
    println("  Preconditions:  P=$(round(m[:pre_precision]; digits=3))  R=$(round(m[:pre_recall]; digits=3))  F1=$(round(m[:pre_f1]; digits=3))")
    println("  Effects:        P=$(round(m[:eff_precision]; digits=3))  R=$(round(m[:eff_recall]; digits=3))  F1=$(round(m[:eff_f1]; digits=3))")

    if verbose
        for (aname, oracle_schema) in sort!(collect(oracle_schemas); by=first)
            println("\n--- Action: $aname ---")
            println("  Oracle:  pre=$(length(oracle_schema.preconditions)) add=$(length(oracle_schema.add_effects)) del=$(length(oracle_schema.del_effects))")
            if haskey(learned.actions, aname)
                la = learned.actions[aname]
                println("  Learned: pre=$(length(la.preconditions)) add=$(length(la.add_effects)) del=$(length(la.del_effects)) ($(la.n_traces) traces)")
                am = m[:per_action][aname]
                println("  Pre F1=$(round(am[:pre_f1]; digits=3))  Eff F1=$(round(am[:eff_f1]; digits=3))")

                learned_pre = Set(_term_key(t) for t in la.preconditions)
                missed_pre = setdiff(oracle_schema.preconditions, learned_pre)
                extra_pre = setdiff(learned_pre, oracle_schema.preconditions)
                if !isempty(missed_pre)
                    println("  Missed preconditions: ", join(sort!(collect(missed_pre)), ", "))
                end
                if !isempty(extra_pre)
                    println("  Extra preconditions:  ", join(sort!(collect(extra_pre)), ", "))
                end
            else
                println("  Learned: NOT FOUND")
            end
        end
    end
end

end
