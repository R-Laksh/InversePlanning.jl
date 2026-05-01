using PDDL, SymbolicPlanners
using Gen, GenParticleFilters
using InversePlanning
using DataFrames, CSV, JLD2, Statistics

include("utils.jl")
include("../src/L1DomainLearnerSAT.jl")
include("../src/DomainComparison.jl")
include("../src/TraceGenerator.jl")
include("../src/ExperimentRunner.jl")

using .L1DomainLearnerSAT
L1DomainLearner = L1DomainLearnerSAT
using .DomainComparison
using .TraceGenerator
using .ExperimentRunner
using .ExperimentRunner.Metrics

EX_DIR = @__DIR__
ORACLE_DOMAIN_PATH = joinpath(EX_DIR, "domain.pddl")
PROBLEMS_DIR = joinpath(EX_DIR, "problems")
OUT_DIR = joinpath(EX_DIR, "results", "l1_sat_convergence")

mkpath(OUT_DIR)
mkpath(joinpath(OUT_DIR, "checkpoints"))

CHECKPOINTS = [5, 10, 15, 20, 30, 50]
N_PARTICLES = 120
SEARCH_NOISES = [0.0]
SHARED_PREDS = Set([:on, :ontable, :clear])

GOAL_WORDS_BY_PROBLEM = [
    ("problem-0.pddl", ["cab", "abc", "bac", "acb", "bca"]),
    ("problem-1.pddl", ["draw", "crow", "rope", "power", "wade"]),
    ("problem-2.pddl", ["starch", "chart", "trash", "stack", "track"]),
    ("problem-3.pddl", ["mother", "warmth", "mower", "water", "tawer"]),
]

function load_learned_domain_pddl(learned::LearnedDomain)
    pddl_str = to_pddl_string(learned; typed=true)
    tmpfile = joinpath(OUT_DIR, "_learned_tmp.pddl")
    open(tmpfile, "w") do f
        write(f, pddl_str)
    end
    return load_domain(tmpfile)
end

function main(; n_max_traj=maximum(CHECKPOINTS))
    oracle_domain = load_domain(ORACLE_DOMAIN_PATH)

    # Load problems and goals
    problems = []
    goal_sets = []
    goal_names_by_problem = []
    for (pfile, words) in GOAL_WORDS_BY_PROBLEM
        problem = load_problem(joinpath(PROBLEMS_DIR, pfile))
        push!(problems, problem)
        gw = sort(words)
        push!(goal_names_by_problem, gw)
        push!(goal_sets, [word_to_terms(w) for w in gw])
    end

    println("Generating $n_max_traj training trajectories...")
    traj_results = generate_training_trajectories(
        oracle_domain, problems, goal_sets;
        n_total=n_max_traj, search_noises=SEARCH_NOISES)
    println("  Generated $(length(traj_results)) trajectories")

    all_traces = ActionTrace[]
    trace_counts = Int[]
    for tr in traj_results
        new_traces = extract_traces(oracle_domain, tr.trajectory, tr.actions)
        append!(all_traces, new_traces)
        push!(trace_counts, length(new_traces))
    end
    traj_end = cumsum(trace_counts)
    println("  Total action traces: $(length(all_traces))")

    println("\nRunning oracle SIPS on test trajectories...")
    oracle_cache = Dict{Int, NamedTuple}()

    for (pi, (pfile, words)) in enumerate(GOAL_WORDS_BY_PROBLEM)
        problem = problems[pi]
        s0 = initstate(oracle_domain, problem)
        oracle_domain_c, s0 = PDDL.compiled(oracle_domain, s0)
        spec = Specification(problem)

        planner_gt = AStarPlanner(FFHeuristic(), save_search=true)
        sol = invokelatest(planner_gt, oracle_domain_c, s0, spec)
        traj = sol.trajectory
        actions = collect(sol)

        gw = sort(words)
        goals = [word_to_terms(w) for w in gw]
        true_idx = invokelatest(ExperimentRunner.find_true_goal_idx, oracle_domain_c, traj[end], goals)
        obs_terms = invokelatest(ExperimentRunner.compute_obs_terms, oracle_domain_c, s0, SHARED_PREDS)

        P_oracle, _ = invokelatest(ExperimentRunner.run_sips,
            oracle_domain_c, s0, traj, obs_terms, goals;
            n_particles=N_PARTICLES)

        oracle_cache[pi] = (
            P_oracle=P_oracle, true_idx=true_idx, traj=traj, actions=actions,
            obs_terms=obs_terms, s0=s0, goals=goals, goal_names=gw,
            problem_file=pfile)

        println("  Problem $pi ($pfile): oracle AUC=$(round(auc_true_goal(P_oracle, true_idx); digits=3)), true_goal=$(gw[true_idx])")
    end

    println("\nRunning convergence evaluation...")
    rows = DataFrame()

    n_total_traj = length(traj_results)
    traj_checkpoints = [n for n in CHECKPOINTS if n <= n_total_traj]
    if isempty(traj_checkpoints) || last(traj_checkpoints) < n_total_traj
        push!(traj_checkpoints, n_total_traj)
    end
    println("  Checkpoints (by trajectory count): $traj_checkpoints")

    for n_traj in traj_checkpoints
        n = traj_end[n_traj]
        println("\n--- Checkpoint: $n_traj trajectories ($n action traces) ---")
        traces_subset = all_traces[1:n]

        learned = learn_domain(traces_subset; name=Symbol("learned_$(n_traj)"), oracle_domain=oracle_domain, max_extra_params=2, expand_hidden_params=true, prune_disconnected_precs=true)
        println("  Learned $(length(learned.actions)) actions, $(length(learned.predicates)) predicates")

        structural = compare_domains(learned, oracle_domain)
        println("  Structural: pre_f1=$(round(structural[:pre_f1]; digits=3)) eff_f1=$(round(structural[:eff_f1]; digits=3)) action_cov=$(round(structural[:action_coverage]; digits=3))")

        learned_pddl = nothing
        try
            learned_pddl = load_learned_domain_pddl(learned)
        catch e
            @warn "Failed to load learned domain as PDDL: $e"
        end

        jsds = Float64[]
        aucs_learned = Float64[]
        aucs_oracle = Float64[]
        ttcs_learned = Int[]
        ttcs_oracle = Int[]

        for pi in sort(collect(keys(oracle_cache)))
            cached = oracle_cache[pi]
            if learned_pddl === nothing
                push!(jsds, NaN)
                push!(aucs_learned, 0.0)
                push!(aucs_oracle, auc_true_goal(cached.P_oracle, cached.true_idx))
                push!(ttcs_learned, -1)
                push!(ttcs_oracle, -1)
                continue
            end

            try
                s0_learned = initstate(learned_pddl, problems[pi])
                learned_pddl_c, s0_learned = PDDL.compiled(learned_pddl, s0_learned)
                P_learned, _ = invokelatest(ExperimentRunner.run_sips,
                    learned_pddl_c, s0_learned, cached.traj, cached.obs_terms, cached.goals;
                    n_particles=N_PARTICLES)

                m = episode_metrics(cached.P_oracle, P_learned, cached.true_idx)
                push!(jsds, m[:mean_jsd])
                push!(aucs_learned, m[:auc_other])
                push!(aucs_oracle, m[:auc_oracle])
                push!(ttcs_learned, m[:ttc_other])
                push!(ttcs_oracle, m[:ttc_oracle])

                println("  Problem $pi: JSD=$(round(m[:mean_jsd]; digits=4)) AUC_learned=$(round(m[:auc_other]; digits=3)) AUC_oracle=$(round(m[:auc_oracle]; digits=3))")
            catch e
                @warn "SIPS failed for problem $pi with learned domain: $e"
                push!(jsds, NaN)
                push!(aucs_learned, 0.0)
                push!(aucs_oracle, auc_true_goal(cached.P_oracle, cached.true_idx))
                push!(ttcs_learned, -1)
                push!(ttcs_oracle, -1)
            end
        end

        valid_jsds = filter(!isnan, jsds)
        push!(rows, (
            n_trajectories = n_traj,
            n_action_traces = n,
            mean_jsd = isempty(valid_jsds) ? NaN : mean(valid_jsds),
            mean_auc_learned = mean(aucs_learned),
            mean_auc_oracle = mean(aucs_oracle),
            mean_ttc_learned = mean(ttcs_learned),
            mean_ttc_oracle = mean(ttcs_oracle),
            pre_f1 = structural[:pre_f1],
            eff_f1 = structural[:eff_f1],
            action_coverage = structural[:action_coverage],
            n_actions_learned = length(learned.actions),
        ))

        pddl_str = to_pddl_string(learned; typed=true)
        @save joinpath(OUT_DIR, "checkpoints", "checkpoint_traj$(n_traj).jld2") learned pddl_str n_traj n jsds aucs_learned aucs_oracle
    end

    CSV.write(joinpath(OUT_DIR, "convergence.csv"), rows)
    println("\n=== Results ===")
    println(rows)
    println("\nWrote: ", joinpath(OUT_DIR, "convergence.csv"))

    final_learned = learn_domain(all_traces; name=:learned_final, oracle_domain=oracle_domain, max_extra_params=2, expand_hidden_params=true, prune_disconnected_precs=true)
    final_pddl = to_pddl_string(final_learned; typed=true)
    open(joinpath(OUT_DIR, "learned_domain_final.pddl"), "w") do f
        write(f, final_pddl)
    end
    println("Wrote: ", joinpath(OUT_DIR, "learned_domain_final.pddl"))

    println("\n=== Final Domain Comparison ===")
    DomainComparison.print_comparison(final_learned, oracle_domain)

    return rows
end

main()
