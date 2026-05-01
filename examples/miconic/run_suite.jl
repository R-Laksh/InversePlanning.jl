using PDDL, SymbolicPlanners
using Gen, GenParticleFilters
using InversePlanning
using DataFrames, CSV, JLD2, Statistics

include("../src/ExperimentRunner.jl")
using .ExperimentRunner

EX_DIR = @__DIR__
DOMAIN_STEP = joinpath(EX_DIR, "miconic_step.pddl")
DOMAIN_JUMP = joinpath(EX_DIR, "miconic_jump.pddl")
PROBLEMS_DIR = joinpath(EX_DIR, "problems")

const GOAL_SPECS_BY_PROBLEM = Dict(
    "problem-1.pddl" => [[:p1], [:p2], [:p3]],
    "problem-2.pddl" => [[:p1], [:p2], [:p3], [:p4]],
    "problem-3.pddl" => [[:p1, :p2], [:p1, :p4], [:p2, :p3], [:p3, :p4]],
    "problem-4.pddl" => [[:p1, :p3], [:p1, :p4], [:p2, :p3], [:p2, :p4]],
)

MICONIC_PREDS = [Symbol("lift-at"), :at, :in, :served]

specs = ExperimentSpec[]
for pfile in sort(filter(f -> endswith(f, ".pddl"), readdir(PROBLEMS_DIR)))
    spec_list = GOAL_SPECS_BY_PROBLEM[pfile]
    goals  = [Term[Compound(:served, [Const(p)]) for p in s] for s in spec_list]
    gnames = [join(String.(s), "+") for s in spec_list]
    push!(specs, ExperimentSpec(
        "miconic_step_vs_jump",
        SharedFluentsMismatch(MICONIC_PREDS),
        DOMAIN_STEP,
        DOMAIN_JUMP,
        [joinpath(PROBLEMS_DIR, pfile)],
        [joinpath(PROBLEMS_DIR, pfile)],
        goals, gnames,
    ))
end

ExperimentRunner.run_suite(specs;
    outdir=joinpath(EX_DIR, "results"), n_particles=120)
