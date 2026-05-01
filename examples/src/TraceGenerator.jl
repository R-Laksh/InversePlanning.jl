module TraceGenerator

using PDDL, SymbolicPlanners

export generate_trace, generate_training_trajectories, TraceConfig, TrajectoryResult

struct TraceConfig
    problem_idx::Int
    goal_idx::Int
    search_noise::Float64
end

struct TrajectoryResult
    trajectory::Vector    # states, length T+1
    actions::Vector{Term} # actions, length T
    config::TraceConfig
end

"""
    generate_trace(domain, s0, goal_terms; search_noise=0.1, heuristic=FFHeuristic())

Generate a single stochastic trajectory by planning with ProbAStarPlanner.
"""
function generate_trace(domain, s0, goal_terms;
                        search_noise::Float64=0.1,
                        heuristic=FFHeuristic())
    spec = Specification(goal_terms)
    h = precomputed(heuristic, domain, s0)
    planner = ProbAStarPlanner(h, search_noise=search_noise)
    try
        sol = planner(domain, s0, spec)
        actions = collect(sol)
        traj = PDDL.simulate(domain, s0, actions)
        return traj, actions
    catch e
        @warn "Planning failed: $e"
        return nothing, nothing
    end
end

"""
    generate_training_trajectories(domain, problems, goal_sets;
        n_total=50, search_noises=[0.1, 0.3, 0.5, 1.0],
        heuristic=FFHeuristic())

Generate a pool of training trajectories by round-robin cycling through
(problem, goal, noise) configurations.
"""
function generate_training_trajectories(domain, problems, goal_sets;
                                        n_total::Int=50,
                                        search_noises=[0.1, 0.3, 0.5],
                                        heuristic=FFHeuristic(),
                                        max_passes::Int=3)
    results = TrajectoryResult[]

    for pi in 1:length(problems)
        s0 = initstate(domain, problems[pi])
        h = precomputed(heuristic, domain, s0)

        for gi in 1:length(goal_sets[pi])
            goal = goal_sets[pi][gi]

            for noise in search_noises
                println("Generating trajectory for problem $pi, goal $gi, noise $noise...")
                cfg = TraceConfig(pi, gi, noise)
                spec = Specification(goal)

                try
                    if noise == 0.0
                        planner = AStarPlanner(FFHeuristic(), save_search=true)
                        sol = planner(domain, s0, spec)
                    else
                        planner = ProbAStarPlanner(h, search_noise=noise)
                        sol = planner(domain, s0, spec)
                    end

                    actions = collect(sol)
                    traj = PDDL.simulate(domain, s0, actions)
                    push!(results, TrajectoryResult(traj, actions, cfg))
                catch e
                    @warn "Planning failed" cfg exception=(e, catch_backtrace())
                end
            end
        end
    end

    return results
end

end
