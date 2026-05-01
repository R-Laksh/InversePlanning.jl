module WorldPriorHelpers

using PDDL, SymbolicPlanners
using Gen, GenParticleFilters
using InversePlanning

export DomainSpec, goal_addr, domain_addr,
       make_goal_prior, make_joint_init_strata,
       build_world_config, make_world_config_prior,
       domain_probvec

const goal_addr = :init => :agent => :goal => :goal
const domain_addr = :init => :world_config => :domain_id

struct DomainSpec
    name::Symbol
    domain::Any
    analysis_domain::Any
    analysis_state::Any
end

function make_goal_prior(goals)
    @gen function goal_prior_local()
        goal ~ uniform_discrete(1, length(goals))
        return Specification(goals[goal])
    end
    return goal_prior_local
end

function make_joint_init_strata(domains, goals)
    return choiceproduct((domain_addr, 1:length(domains)), (goal_addr, 1:length(goals)))
end

function build_world_config(domain, state, goals;
                            analysis_domain=domain,
                            analysis_state=state,
                            heuristic_fn=nothing,
                            search_noise::Float64=0.0,
                            obs_builder=nothing,
                            act_epsilon::Float64=0.01,
                            use_rths::Bool=false)
    if heuristic_fn !== nothing
        heuristic = heuristic_fn(analysis_domain, analysis_state)
    else
        heuristic = precomputed(FFHeuristic(), analysis_domain, analysis_state)
    end
    goal_prior = make_goal_prior(goals)

    if use_rths
        planner = RTHS(heuristic=heuristic, n_iters=1, max_nodes=2^14, fail_fast=true)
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
    else
        planner = ProbAStarPlanner(heuristic, search_noise=search_noise)
        agent_config = AgentConfig(
            domain, planner;
            goal_config = StaticGoalConfig(goal_prior),
            replan_args = (
                prob_replan = 0.1,
                budget_dist = shifted_neg_binom,
                budget_dist_args = (2, 0.05, 1),
            ),
            act_epsilon = act_epsilon,
        )
    end

    obs_params, _ = obs_builder(analysis_domain, analysis_state)

    return WorldConfig(
        agent_config = agent_config,
        env_config = PDDLEnvConfig(domain, state),
        obs_config = MarkovObsConfig(domain, obs_params),
    )
end

"""
Returns a Gen function implementing a prior over world configurations.
"""
function make_world_config_prior(domains, init_states, goals;
                                 heuristic_fn=nothing,
                                 obs_builder=nothing,
                                 search_noise::Float64=0.1,
                                 act_epsilon::Float64=0.05,
                                 use_rths::Bool=false)
    @gen function world_config_prior()
        domain_id ~ uniform_discrete(1, length(domains))
        spec = domains[domain_id]
        init_state = init_states[domain_id]
        return build_world_config(
            spec.domain,
            init_state,
            goals;
            analysis_domain = spec.analysis_domain,
            analysis_state = spec.analysis_state,
            heuristic_fn = heuristic_fn,
            search_noise = search_noise,
            act_epsilon = act_epsilon,
            obs_builder = obs_builder,
            use_rths = use_rths,
        )
    end
    return world_config_prior
end

function _get_domain_id_from_trace(tr)
    chs = get_choices(tr)

    for addr in (
        :init => :world_config => :domain_id,
        :world_config => :domain_id,
        :init => :domain_id,
        :domain_id,
    )
        try
            return Int(chs[addr]), addr
        catch
        end
    end

    return nothing, nothing
end

function domain_probvec(pf, domains; debug=false)
    n = length(domains)
    probs = zeros(Float64, n)

    # normalize particle weights safely
    logw = pf.log_weights
    m = maximum(logw)
    w = exp.(logw .- m)
    w ./= sum(w)

    found_addr = nothing
    n_found = 0

    for (tr, wi) in zip(pf.traces, w)
        d, addr = _get_domain_id_from_trace(tr)
        if d !== nothing
            probs[d] += wi
            found_addr = addr
            n_found += 1
        end
    end

    if debug
        @show found_addr
        @show n_found length(pf.traces)
        @show probs sum(probs)
    end

    return probs
end

end
