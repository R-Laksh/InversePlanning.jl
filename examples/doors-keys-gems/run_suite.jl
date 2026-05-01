using PDDL, SymbolicPlanners
using Gen  # for `normal` distribution used in ObsNoiseParams
using InversePlanning

include("utils.jl")
include("../src/ExperimentRunner.jl")
using .ExperimentRunner


function dkg_obs_params(domain, state)
    params = ObsNoiseParams(
        (pddl"(xpos)", normal, 1.0),
        (pddl"(ypos)", normal, 1.0),
        (pddl"(forall (?d - door) (locked ?d))", 0.05),
        (pddl"(forall (?i - item) (has ?i))", 0.05),
        (pddl"(forall (?i - item) (offgrid ?i))", 0.05),
    )
    return ground_obs_params(params, domain, state)
end

PROB_DIR = joinpath(@__DIR__, "problems", "conn")

spec = ExperimentSpec(
    "doors_keys_key_vs_nokey",
    SharedFluentsMismatch(; obs_params_fn=dkg_obs_params),
    joinpath(@__DIR__, "grid_agent.pddl"),
    joinpath(@__DIR__, "grid_observer.pddl"),
    [joinpath(PROB_DIR, "problem-$i.pddl") for i in 3:7],
    [joinpath(PROB_DIR, "problem-$i.pddl") for i in 3:7],
    @pddl("(has gem1)", "(has gem2)", "(has gem3)"),
    ["red", "yellow", "blue"],
    (dom, st) -> RelaxedMazeDist(),
)

ExperimentRunner.run_suite([spec];
    outdir=joinpath(@__DIR__, "results"), n_particles=120)
