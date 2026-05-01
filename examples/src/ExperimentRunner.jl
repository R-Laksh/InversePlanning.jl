module ExperimentRunner

using PDDL, SymbolicPlanners
using Gen, GenParticleFilters
using InversePlanning
using DataFrames, CSV, Statistics, Printf
using JLD2

include("Metrics.jl")
using .Metrics

export ExperimentMode, SharedFluentsMismatch, PairedProblemsIsomorphic
export ExperimentSpec, run_suite, run_sips


abstract type ExperimentMode end

"""
SharedFluentsMismatch: generate trajectory in domain A, run SIPS in both A and B
using state-based observation on shared predicates.

When `obs_params_fn` is `nothing` (default), observation params are auto-generated
from `obs_predicates` via `ObsNoiseParams(domain, state, pred_noise=...)`.

When `obs_params_fn` is provided, it is called as `obs_params_fn(domain, state)`
to produce custom `ObsNoiseParams` (e.g. DKG with per-predicate noise levels).
"""
struct SharedFluentsMismatch <: ExperimentMode
    obs_predicates::Set{Symbol}
    pred_noise::Float64
    obs_params_fn::Union{Nothing, Function}
end
SharedFluentsMismatch(preds; pred_noise=0.05) =
    SharedFluentsMismatch(Set{Symbol}(preds), pred_noise, nothing)
SharedFluentsMismatch(; obs_params_fn, pred_noise=0.05) =
    SharedFluentsMismatch(Set{Symbol}(), pred_noise, obs_params_fn)

struct PairedProblemsIsomorphic <: ExperimentMode end

"""
    ExperimentSpec

Describes a single experiment (a set of episodes comparing two domains).
"""
struct ExperimentSpec
    "unique identifier for results directory"
    name::String
    "SharedFluentsMismatch or PairedProblemsIsomorphic"
    mode::ExperimentMode
    "path to oracle PDDL domain"
    domain_A::String
    "path to comparison PDDL domain"
    domain_B::String
    "List of problem file paths for domain A"
    problems_A::Vector{String}
    "List of problem file paths for domain B (same length as A)"
    problems_B::Vector{String}
    "Vector of goal terms (each term is a goal condition)"
    goal_terms::Vector{Any}
    "Readable goal names (same length as goal_terms)"
    goal_names::Vector{String}
    "Heuristic` for ProbAStarPlanner"
    heuristic_fn::Function
end

function ExperimentSpec(name, mode, dA, dB, pA, pB, goals, gnames)
    ExperimentSpec(name, mode, dA, dB, pA, pB, goals, gnames,
                   (dom, st) -> precomputed(FFHeuristic(), dom, st))
end

function make_goal_prior(goals)
    @gen function goal_prior_local()
        goal ~ uniform_discrete(1, length(goals))
        return Specification(goals[goal])
    end
    return goal_prior_local
end


"""
Generate a deterministic ground-truth trajectory and action sequence.
Uses AStarPlanner for exact optimal plan.
"""
function plan_and_simulate(domain, problem; heuristic=FFHeuristic())
    s0 = initstate(domain, problem)
    spec = Specification(problem)
    planner = AStarPlanner(heuristic, save_search=true)
    sol = planner(domain, s0, spec)
    actions = collect(sol)
    traj = PDDL.simulate(domain, s0, actions)
    return s0, spec, sol, traj, actions
end

const GOAL_ADDR = :init => :agent => :goal => :goal

"""
    run_sips(domain, state_init, obs_traj, obs_terms, goals; kwargs...)

Run SIPS particle filter using ProbAStarPlanner with epsilon-greedy action model,
conditioning on observed states via MarkovObsConfig.

Returns posterior matrix P (G x T) and the logged data.
"""
function run_sips(domain, state_init, obs_traj::AbstractVector,
                  obs_terms::AbstractVector{<:Term}, goals;
                  n_particles=120, period=2,
                  heuristic_fn=(dom, st) -> precomputed(FFHeuristic(), dom, st),
                  search_noise=0.1, act_epsilon=0.05,  # unused with RTHS
                  pred_noise=0.05,
                  obs_params=nothing)

    goal_prior = make_goal_prior(goals)
    goal_strata = choiceproduct((GOAL_ADDR, 1:length(goals)))

    heuristic = heuristic_fn(domain, state_init)
    # planner = ProbAStarPlanner(heuristic, search_noise=search_noise)
    planner = RTHS(heuristic=heuristic, n_iters=1, max_nodes=2^14, fail_fast=true)

    # agent_config = AgentConfig(
    #     domain, planner;
    #     goal_config = StaticGoalConfig(goal_prior),
    #     replan_args = (
    #         prob_replan = 0.1,
    #         budget_dist = shifted_neg_binom,
    #         budget_dist_args = (2, 0.05, 1),
    #     ),
    #     act_epsilon = act_epsilon,
    # )
    agent_config = AgentConfig(
        domain, planner;
        goal_config = StaticGoalConfig(goal_prior),
        replan_args = (
            plan_at_init = true,
            prob_replan  = 0,
            prob_refine  = 1.0,
            rand_budget  = false,
        ),
        act_config = BoltzmannActConfig(1.0),
    )

    if obs_params === nothing
        obs_params = ObsNoiseParams(domain, state_init, pred_noise=pred_noise)
    end

    world_config = WorldConfig(
        agent_config = agent_config,
        env_config = PDDLEnvConfig(domain, state_init),
        obs_config = MarkovObsConfig(domain, obs_params),
    )

    logger = DataLoggerCallback(
        t = (t, obs, pf) -> t,
        goal_probs = (t, obs, pf) -> probvec(pf, GOAL_ADDR, 1:length(goals)),
        lml_est = pf -> log_ml_estimate(pf),
    )

    t_obs_iter = state_choicemap_pairs(obs_traj, obs_terms; batch_size=1)

    sips = SIPS(world_config, resample_cond=:ess, rejuv_cond=:periodic,
                rejuv_kernel=ReplanKernel(2), period=period)
    sips(n_particles, t_obs_iter; init_args=(init_strata=goal_strata,), callback=logger)

    P = reduce(hcat, logger.data[:goal_probs])  # (G, T)
    return P, logger
end

"""
Compute ground observation terms for a domain/state, filtered to `preds`.
"""
function compute_obs_terms(domain, state, preds::Set{Symbol}; pred_noise=0.05)
    obs_params = ObsNoiseParams(domain, state, pred_noise=pred_noise)
    obs_terms = Term[]
    for term in keys(obs_params)
        if term isa Compound && term.name in preds
            push!(obs_terms, term)
        end
    end
    return obs_terms
end

function find_true_goal_idx(domain, final_state, goals)
    idx = findfirst(g -> satisfy(domain, final_state, g), goals)
    return idx === nothing ? 1 : idx
end

"""
    run_suite(specs; outdir="results", n_particles=120, kwargs...)

Run a suite of experiments. For each spec, iterates over problems,
generates trajectories, runs SIPS, computes metrics, and saves results.
"""
function run_suite(specs::Vector{ExperimentSpec};
                   outdir="results", n_particles=120, kwargs...)
    mkpath(outdir)
    rows = DataFrame()

    for spec in specs
        @info "Running experiment: $(spec.name)"
        expdir = joinpath(outdir, spec.name)
        mkpath(joinpath(expdir, "episodes"))

        domainA = load_domain(spec.domain_A)
        domainB = load_domain(spec.domain_B)

        for i in 1:length(spec.problems_A)
            pA_path = spec.problems_A[i]
            pB_path = spec.problems_B[i]

            problemA = load_problem(pA_path)
            s0A, specA, solA, trajA, actionsA = plan_and_simulate(
                domainA, problemA; heuristic=FFHeuristic())

            goals = spec.goal_terms
            true_idx_A = find_true_goal_idx(domainA, trajA[end], goals)

            if spec.mode isa SharedFluentsMismatch
                s0B = initstate(domainB, problemA)

                # build obs params and terms
                if spec.mode.obs_params_fn !== nothing
                    # Custom obs params (e.g. DKG with per-predicate noise)
                    obs_params_A = spec.mode.obs_params_fn(domainA, s0A)
                    obs_terms = collect(keys(obs_params_A))
                    obs_params_B = spec.mode.obs_params_fn(domainB, s0B)
                else
                    # generate from predicate filter
                    obs_terms = compute_obs_terms(domainA, s0A, spec.mode.obs_predicates;
                        pred_noise=spec.mode.pred_noise)
                    obs_params_A = nothing
                    obs_params_B = nothing
                end

                P_oracle, _ = invokelatest(run_sips, domainA, s0A, trajA, obs_terms, goals;
                    n_particles=n_particles, heuristic_fn=spec.heuristic_fn,
                    obs_params=obs_params_A, pred_noise=spec.mode.pred_noise, kwargs...)

                P_mismatch, _ = invokelatest(run_sips, domainB, s0B, trajA, obs_terms, goals;
                    n_particles=n_particles, heuristic_fn=spec.heuristic_fn,
                    obs_params=obs_params_B, pred_noise=spec.mode.pred_noise, kwargs...)

                m = episode_metrics(P_oracle, P_mismatch, true_idx_A)

                ep_id = basename(pA_path)
                @save joinpath(expdir, "episodes", "$(ep_id).jld2") P_oracle P_mismatch true_idx_A actionsA trajA

                push!(rows, _make_row(spec, ep_id, "shared_mismatch", true_idx_A, m))

            elseif spec.mode isa PairedProblemsIsomorphic
                error("PairedProblemsIsomorphic not yet updated for state observation")
            else
                error("Unknown experiment mode: $(spec.mode)")
            end
        end

        CSV.write(joinpath(expdir, "summary.csv"), rows[rows.experiment .== spec.name, :])
        @info "Wrote $(spec.name) summary.csv"
    end

    CSV.write(joinpath(outdir, "all_summary.csv"), rows)
    @info "Wrote all_summary.csv"
    return rows
end

function _make_row(spec, ep_id, mode_str, true_idx, m)
    return (
        experiment = spec.name,
        episode = ep_id,
        mode = mode_str,
        true_goal = spec.goal_names[true_idx],
        auc_oracle = m[:auc_oracle],
        auc_other  = m[:auc_other],
        ttc_oracle = m[:ttc_oracle],
        ttc_other  = m[:ttc_other],
        mean_jsd   = m[:mean_jsd],
        mean_tv    = m[:mean_tv],
        avg_rank_oracle = m[:avg_rank_oracle],
        avg_rank_other  = m[:avg_rank_other],
        brier_other = m[:brier_other],
        nll_other   = m[:nll_other],
        lockin_time = m[:lockin_time],
        lockin_goal = m[:lockin_goal],
    )
end

end
