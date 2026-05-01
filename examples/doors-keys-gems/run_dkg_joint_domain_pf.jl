using PDDL, SymbolicPlanners
using Gen, GenParticleFilters
using InversePlanning
using DataFrames, CSV, JLD2, Statistics

include("utils.jl")
include("../src/WorldPriorHelpers.jl")
using .WorldPriorHelpers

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

normalized_auc(v::AbstractVector) = mean(v)

function entropy_bits(p::AbstractVector)
    q = p[p .> 0]
    return -sum(q .* log2.(q))
end

function top1_switches(P::AbstractMatrix)
    idxs = [argmax(P[:, t]) for t in 1:size(P, 2)]
    return sum(idxs[t] != idxs[t+1] for t in 1:length(idxs)-1)
end

const EX_DIR = @__DIR__
const DOMAIN_AGENT = joinpath(EX_DIR, "grid_agent.pddl")
const DOMAIN_OBSERVER = joinpath(EX_DIR, "grid_observer.pddl")
const PROBLEMS_DIR = joinpath(EX_DIR, "problems/conn")
const OUT_DIR = joinpath(EX_DIR, "results", "dkg_joint_domain")



function dkg_obs_terms(domain, state)
    ungrounded = ObsNoiseParams(
        (pddl"(xpos)", normal, 1.0),
        (pddl"(ypos)", normal, 1.0),
        (pddl"(forall (?d - door) (locked ?d))", 0.05),
        (pddl"(forall (?i - item) (has ?i))", 0.05),
        (pddl"(forall (?i - item) (offgrid ?i))", 0.05),
    )
    obs_params = ground_obs_params(ungrounded, domain, state)
    obs_terms = collect(keys(obs_params))
    return obs_params, obs_terms
end

function goals_for_problem(s0)
    gem_objs = sort(collect(PDDL.get_objects(s0, :gem)); by=string)
    goal_names = [string(g) for g in gem_objs]
    goals = [[Compound(:has, Term[g])] for g in gem_objs]
    return goal_names, goals
end

function find_true_goal_idx(domain, final_state, goals)
    for (i, g) in enumerate(goals)
        if all(satisfy(domain, final_state, t) for t in g)
            return i
        end
    end
    error("No goal satisfied at final state")
end

function run_joint_sips(world_prior, obs_traj, obs_terms, domains, goals; n_particles=150)
    init_strata = make_joint_init_strata(domains, goals)
    goal_support = 1:length(goals)

    logger = DataLoggerCallback(
        t = (t, pf) -> t,
        goal_probs = (t, pf) -> probvec(pf, goal_addr, goal_support),
        domain_probs = (t, pf) -> domain_probvec(pf, domains),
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
        goal_probs   = reduce(hcat, logger.data[:goal_probs]),
        domain_probs = reduce(hcat, logger.data[:domain_probs]),
        lml          = logger.data[:lml_est],
    )
end

function main(; n_particles=150)
    mkpath(OUT_DIR)
    mkpath(joinpath(OUT_DIR, "episodes"))

    agent_domain = load_domain(DOMAIN_AGENT)
    observer_domain = load_domain(DOMAIN_OBSERVER)

    problem_files = sort(filter(f -> endswith(f, ".pddl"), readdir(PROBLEMS_DIR)))
    rows = DataFrame()

    for pf in problem_files
        problem_path = joinpath(PROBLEMS_DIR, pf)
        problem = load_problem(problem_path)
        s0_agent = initstate(agent_domain, problem)

        goal_names, goals = goals_for_problem(s0_agent)
        if length(goals) < 2
            println("Skipping $pf — only $(length(goals)) gem candidate")
            continue
        end
        println("\n=== Joint PF: $pf ===")

        # Ground-truth trajectory under agent domain
        planner_gt = AStarPlanner(RelaxedMazeDist(), save_search=true)
        sol        = planner_gt(agent_domain, s0_agent, Specification(problem))
        obs_traj   = sol.trajectory

        _, obs_terms = dkg_obs_terms(agent_domain, s0_agent)
        true_idx = find_true_goal_idx(agent_domain, obs_traj[end], goals)
        println("  True goal : $(goal_names[true_idx])")
        println("  Traj len  : $(length(obs_traj)) steps")
        println("  Goal set  : $goal_names")

        s0_observer = initstate(observer_domain, problem)
        domains = [
            DomainSpec(:agent, agent_domain, agent_domain, s0_agent),
            DomainSpec(:observer, observer_domain, observer_domain, s0_observer),
        ]
        init_states = [s0_agent, s0_observer]

        world_prior = make_world_config_prior(
            domains, init_states, goals;
            obs_builder = dkg_obs_terms,
            heuristic_fn = (d, s) -> RelaxedMazeDist(), use_rths=true
        )

        out = run_joint_sips(world_prior, obs_traj, obs_terms, domains, goals; n_particles)
        goal_probs = out.goal_probs
        domain_probs = out.domain_probs

        agent_probs = domain_probs[1, :]
        observer_probs = domain_probs[2, :]
        true_goal_probs = goal_probs[true_idx, :]

        println("  final P(true goal)=$(round(true_goal_probs[end]; digits=3))  P(agent domain)=$(round(agent_probs[end]; digits=3))")

        push!(rows, (
            episode                 = pf,
            true_goal               = goal_names[true_idx],
            final_p_true_goal       = true_goal_probs[end],
            final_p_agent_domain    = agent_probs[end],
            final_p_observer_domain = observer_probs[end],
            peak_p_observer_domain  = maximum(observer_probs),
            auc_true_goal           = normalized_auc(true_goal_probs),
            auc_agent_domain        = normalized_auc(agent_probs),
            t_goal_conf             = stable_time(true_goal_probs; threshold=0.8, hold=2),
            t_domain_elim           = stable_time(agent_probs; threshold=0.95, hold=2),
            mean_goal_entropy       = mean(entropy_bits(goal_probs[:, t]) for t in 1:size(goal_probs, 2)),
            mean_domain_entropy     = mean(entropy_bits(domain_probs[:, t]) for t in 1:size(domain_probs, 2)),
            goal_top1_switches      = top1_switches(goal_probs),
            n_steps                 = size(goal_probs, 2),
        ))

        @save joinpath(OUT_DIR, "episodes", replace(pf, ".pddl" => ".jld2")) goal_probs domain_probs true_idx goal_names obs_traj
    end

    CSV.write(joinpath(OUT_DIR, "summary.csv"), rows)
    println("\n=== Summary ===")
    println(rows)
    println("\nWrote: ", joinpath(OUT_DIR, "summary.csv"))
    return rows
end

main()
