using PDDL, SymbolicPlanners

include("utils.jl")
include("../src/ExperimentRunner.jl")
using .ExperimentRunner

GOAL_WORDS_BY_PROBLEM = [
    ("problem-0.pddl", ["cab", "abc", "bac", "acb", "bca"]),
    ("problem-1.pddl", ["draw", "crow", "rope", "power", "wade"]),
    ("problem-2.pddl", ["starch", "charts", "trash", "stack", "track"]),
    ("problem-3.pddl", ["mother", "warmth", "mower", "water", "tawer"]),
]

specs = ExperimentSpec[]
for (pfile, words) in GOAL_WORDS_BY_PROBLEM
    gw = sort(words)
    gt = word_to_terms.(gw)
    push!(specs, ExperimentSpec(
        "blocks_macro_vs_micro",
        SharedFluentsMismatch([:on, :ontable, :clear]),
        joinpath(@__DIR__, "domain.pddl"),
        joinpath(@__DIR__, "bw_macro.pddl"),
        [joinpath(@__DIR__, "problems", pfile)],
        [joinpath(@__DIR__, "problems", pfile)],
        gt, gw,
    ))
end

ExperimentRunner.run_suite(specs;
    outdir=joinpath(@__DIR__, "results"), n_particles=120)
