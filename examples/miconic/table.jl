using JLD2, DataFrames, CSV, Statistics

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

OUT_DIR = joinpath(EX_DIR,"miconic_joint_domain_results")
episodes_dir = joinpath(OUT_DIR, "episodes")
rows = DataFrame()

for f in sort(filter(x -> endswith(x, ".jld2"), readdir(episodes_dir)))
    @load joinpath(episodes_dir, f) goal_probs domain_probs true_idx goal_names

    step_probs = domain_probs[1, :]
    jump_probs = domain_probs[2, :]
    true_goal_probs = goal_probs[true_idx, :]

    push!(rows, (
        episode = replace(f, ".jld2" => ""),
        true_goal = goal_names[true_idx],
        peak_p_jump_domain = maximum(jump_probs),
        auc_true_goal = mean(true_goal_probs),
        auc_step_domain = mean(step_probs),
        t_goal_conf = stable_time(true_goal_probs; threshold=0.8, hold=2),
        t_domain_elim = stable_time(step_probs; threshold=0.95, hold=2),
        goal_top1_switches = top1_switches(goal_probs),
        n_steps = size(goal_probs, 2),
    ))
end

CSV.write(joinpath(OUT_DIR, "presentation_summary.csv"), rows)
println(rows)