using PDDL, SymbolicPlanners
using Gen, GenParticleFilters
using InversePlanning
using DataFrames, CSV, JLD2, Statistics

include("../src/WorldPriorHelpers.jl")
using .WorldPriorHelpers

include("../src/Metrics.jl")
using .Metrics

function stable_time(v::AbstractVector; threshold=0.95, hold=2)
    T = length(v)
    for t in 1:T
        t2 = min(T, t + hold - 1)
        if all(v[t:t2] .>= threshold) && all(v[t:end] .>= threshold)
            return t
        end
    end
    return missing
end

function normalized_auc(v::AbstractVector)
    return mean(v)
end

function entropy_bits(p::AbstractVector)
    q = p[p .> 0]
    return -sum(q .* log2.(q))
end

function top1_switches(P::AbstractMatrix)
    idxs = [argmax(P[:, t]) for t in 1:size(P, 2)]
    return sum(idxs[t] != idxs[t+1] for t in 1:length(idxs)-1)
end

EX_DIR = @__DIR__
DOMAIN_STEP = joinpath(EX_DIR, "miconic_step.pddl")
DOMAIN_JUMP = joinpath(EX_DIR, "miconic_jump.pddl")
PROBLEMS_DIR = joinpath(EX_DIR, "problems")
OUT_DIR = joinpath(EX_DIR, "results", "miconic_joint_domain")
mkpath(OUT_DIR)
mkpath(joinpath(OUT_DIR, "episodes"))

function candidate_problem_paths()
    files = filter(f -> endswith(f, ".pddl"), readdir(PROBLEMS_DIR))
    sort!(files)
    return [joinpath(PROBLEMS_DIR, f) for f in files]
end

const GOAL_SPECS_BY_PROBLEM = Dict(
    "problem-1.pddl" => [[:p1], [:p2], [:p3]],
    "problem-2.pddl" => [[:p1], [:p2], [:p3], [:p4]],
    "problem-3.pddl" => [[:p1, :p2], [:p1, :p4], [:p2, :p3], [:p3, :p4]],
    "problem-4.pddl" => [[:p1, :p3], [:p1, :p4], [:p2, :p3], [:p2, :p4]],
)

function goals_for_problem(problem_path::String)
    goal_specs = GOAL_SPECS_BY_PROBLEM[basename(problem_path)]
    goal_names = [join(String.(goal), "+") for goal in goal_specs]
    goals = [
        Term[Compound(:served, [Const(p)]) for p in goal]
        for goal in goal_specs
    ]
    return goal_names, goals
end

function find_true_goal_idx(domain, final_state, goals)
    idx = findfirst(g -> satisfy(domain, final_state, g), goals)
    @assert idx !== nothing
    return idx
end

function make_obs_terms(domain, state)
    obs_params = ObsNoiseParams(domain, state, pred_noise=0.05)
    keep_syms = Set([Symbol("lift-at"), :at, :in])
    obs_terms = Term[]
    for term in keys(obs_params)
        if term isa Compound && term.name in keep_syms
            push!(obs_terms, term)
        end
    end
    return obs_params, obs_terms
end

function run_joint_sips(world_prior, obs_traj, obs_terms, domains, goals; n_particles=150)
    init_strata = WorldPriorHelpers.make_joint_init_strata(domains, goals)
    goal_support = 1:length(goals)

    logger = DataLoggerCallback(
        t = (t, pf) -> t,
        goal_probs = (t, pf) -> probvec(pf, goal_addr, goal_support),
        domain_probs = (t, pf) -> domain_probvec(pf, domains; debug=(t == length(obs_traj))),
        lml_est = pf -> log_ml_estimate(pf),
    )

    t_obs_iter = state_choicemap_pairs(obs_traj, obs_terms; batch_size=1)

    sips = SIPS(world_prior,
                resample_cond=:ess,
                rejuv_cond=:periodic,
                rejuv_kernel=ReplanKernel(2),
                period=2)

    pf_state = sips(n_particles, t_obs_iter;
                    init_args=(init_strata=init_strata,),
                    callback=logger)

    @show domain_probvec(pf_state, domains; debug=true)

    return (
        goal_probs = reduce(hcat, logger.data[:goal_probs]),
        domain_probs = reduce(hcat, logger.data[:domain_probs]),
        lml = logger.data[:lml_est],
    )
end

function main(; n_particles=150)
    rows = DataFrame()
    step_domain = load_domain(DOMAIN_STEP)
    jump_domain = load_domain(DOMAIN_JUMP)

    for problem_path in candidate_problem_paths()
        println("\n=== Joint PF for $(basename(problem_path)) ===")
        problem = load_problem(problem_path)
        goal_names, goals = goals_for_problem(problem_path)

        step_s0 = initstate(step_domain, problem)
        planner_gt = AStarPlanner(FFHeuristic(), save_search=true)
        sol = planner_gt(step_domain, step_s0, Specification(problem))
        obs_traj = sol.trajectory
        _, obs_terms = make_obs_terms(step_domain, step_s0)
        
        true_idx = find_true_goal_idx(step_domain, sol.trajectory[end], goals)

        jump_s0 = initstate(jump_domain, problem)

        domains = [
            DomainSpec(:step, step_domain, step_domain, step_s0),
            DomainSpec(:jump, jump_domain, jump_domain, jump_s0),
        ]
        _, obs_terms = make_obs_terms(step_domain, step_s0)
        init_states = [step_s0, jump_s0]
        world_prior = WorldPriorHelpers.make_world_config_prior(
            domains, init_states, goals; obs_builder=make_obs_terms)

        out = run_joint_sips(world_prior, obs_traj, obs_terms, domains, goals;
                             n_particles=n_particles)
        goal_probs = out.goal_probs
        domain_probs = out.domain_probs

        step_probs = domain_probs[1, :]
        jump_probs = domain_probs[2, :]
        true_goal_probs = goal_probs[true_idx, :]

        push!(rows, (
            episode = basename(problem_path),
            true_goal = goal_names[true_idx],
            final_p_true_goal = true_goal_probs[end],
            final_p_step_domain = step_probs[end],
            final_p_jump_domain = jump_probs[end],
            peak_p_jump_domain = maximum(jump_probs),
            auc_true_goal = normalized_auc(true_goal_probs),
            auc_step_domain = normalized_auc(step_probs),
            t_goal_conf = stable_time(true_goal_probs; threshold=0.8, hold=2),
            t_domain_elim = stable_time(step_probs; threshold=0.95, hold=2),
            mean_goal_entropy = mean(entropy_bits(goal_probs[:, t]) for t in 1:size(goal_probs, 2)),
            mean_domain_entropy = mean(entropy_bits(domain_probs[:, t]) for t in 1:size(domain_probs, 2)),
            goal_top1_switches = top1_switches(goal_probs),
            n_steps = size(goal_probs, 2),
        ))

        @save joinpath(OUT_DIR, "episodes", replace(basename(problem_path), ".pddl" => ".jld2")) goal_probs domain_probs true_idx goal_names obs_traj
    end

    CSV.write(joinpath(OUT_DIR, "summary.csv"), rows)
    println(rows)
end

main()
