using CSV, DataFrames, Statistics
using GLMakie
using JLD2
using PDDL

include("../src/Metrics.jl")
using .Metrics

function load_episode(expdir, episode; mode="shared_mismatch")
    path = joinpath(expdir, "episodes", "$(episode).jld2")
    d = JLD2.load(path)
    if mode == "shared_mismatch"
        return d["P_oracle"], d["P_mismatch"], d["true_idx_A"]
    else
        return d["P_A"], d["P_B"], d["true_idx_A"]
    end
end

function mean_ci(curves::Vector{Vector{Float64}})
    M = reduce(hcat, curves)
    mu = vec(mean(M; dims=2))
    sigma = vec(std(M; dims=2))
    n = size(M, 2)
    se = sigma ./ sqrt(max(n,1))
    return mu, mu .- 1.96 .* se, mu .+ 1.96 .* se
end

function fig_aggregate_true_goal(expdir; out="fig_aggregate.png", mode="shared_mismatch", n=50)
    df = CSV.read(joinpath(expdir, "summary.csv"), DataFrame)
    episodes = df.episode

    oracle_curves = Vector{Vector{Float64}}()
    other_curves  = Vector{Vector{Float64}}()

    for ep in episodes
        P1, P2, true_idx = load_episode(expdir, ep; mode=mode)
        R1 = resample_posterior(P1; n=n)
        R2 = resample_posterior(P2; n=n)
        push!(oracle_curves, vec(view(R1, true_idx, :)))
        push!(other_curves,  vec(view(R2, true_idx, :)))
    end

    muo, lo, hi = mean_ci(oracle_curves)
    mum, lm, hm = mean_ci(other_curves)

    xs = range(0, 1; length=n)

    fig = Figure(size=(900, 350))
    ax = Axis(fig[1,1], title="True-goal posterior vs normalized time",
              xlabel="Normalized time", ylabel="P(true goal)")

    band!(ax, xs, lo, hi, color=(:blue, 0.15))
    lines!(ax, xs, muo, color=:blue, linewidth=3, label="Oracle")

    band!(ax, xs, lm, hm, color=(:red, 0.15))
    lines!(ax, xs, mum, color=:red, linewidth=3, label="Other")

    axislegend(ax, position=:rb)
    save(joinpath(expdir, out), fig)
end

function fig_boxplots(expdir; out="fig_boxplots.png")
    df = CSV.read(joinpath(expdir, "summary.csv"), DataFrame)

    fig = Figure(size=(900, 350))

    clean(v) = [x for x in v if !ismissing(x) && !isnan(x)]

    ax1 = Axis(fig[1,1], title="AUC(true goal)", ylabel="AUC", xlabel="")
    v1 = clean(df.auc_oracle); boxplot!(ax1, fill(1, length(v1)), v1, label="Oracle")
    v2 = clean(df.auc_other);  boxplot!(ax1, fill(2, length(v2)), v2, label="Other")
    ax1.xticks = ([1,2], ["Oracle","Other"])

    ax2 = Axis(fig[1,2], title="Stable TTC (lower is better)", ylabel="timesteps", xlabel="")
    v3 = clean(df.ttc_oracle); boxplot!(ax2, fill(1, length(v3)), v3, label="Oracle")
    v4 = clean(df.ttc_other);  boxplot!(ax2, fill(2, length(v4)), v4, label="Other")
    ax2.xticks = ([1,2], ["Oracle","Other"])

    ax3 = Axis(fig[1,3], title="Mean JSD (trajectory)", ylabel="JSD", xlabel="")
    v5 = clean(df.mean_jsd);   boxplot!(ax3, fill(1, length(v5)), v5)
    ax3.xticks = ([1], ["Oracle vs Other"])

    save(joinpath(expdir, out), fig)
end

function fig_representative_panels(expdir; out="fig_representatives.png", mode="shared_mismatch")
    df = CSV.read(joinpath(expdir, "summary.csv"), DataFrame)
    sort!(df, :mean_jsd)

    # pick median, 90th percentile, worst
    idxs = unique(Int.([clamp(round(Int, 0.50*nrow(df)),1,nrow(df)),
                        clamp(round(Int, 0.90*nrow(df)),1,nrow(df)),
                        nrow(df)]))
    reps = df[idxs, :]

    fig = Figure(size=(1200, 400 * nrow(reps)))

    for (row_i, r) in enumerate(eachrow(reps))
        ep = r.episode
        P_or, P_ot, true_idx = load_episode(expdir, ep; mode=mode)

        T = min(size(P_or,2), size(P_ot,2))
        t = 1:T

        p_true_or = vec(view(P_or, true_idx, 1:T))
        p_true_ot = vec(view(P_ot, true_idx, 1:T))
        ent = traj_entropy(P_ot)[1:T]
        jsd_traj = traj_pairwise(jsd, P_or[:,1:T], P_ot[:,1:T])

        ax1 = Axis(fig[row_i, 1], title="[$ep] P(true goal)", xlabel="t", ylabel="P")
        lines!(ax1, t, p_true_or, color=:blue, linewidth=3, label="Oracle")
        lines!(ax1, t, p_true_ot, color=:red, linewidth=3, label="Other")
        axislegend(ax1, position=:lt)

        ax2 = Axis(fig[row_i, 2], title="Entropy (Other)", xlabel="t", ylabel="H")
        lines!(ax2, t, ent, color=:purple, linewidth=3)

        ax3 = Axis(fig[row_i, 3], title="JSD(Oracle,Other)", xlabel="t", ylabel="JSD")
        lines!(ax3, t, jsd_traj, color=:darkgreen, linewidth=3)
    end

    save(joinpath(expdir, out), fig)
end

function fig_trajectory_with_posteriors(expdir, episode;
        goal_names=["red", "yellow", "blue"],
        goal_colors=[:red, :goldenrod2, :royalblue],
        mode="shared_mismatch",
        out=nothing)
    path = joinpath(expdir, "episodes", "$(episode).jld2")
    d = JLD2.load(path)

    if mode == "shared_mismatch"
        P_or = d["P_oracle"]
        P_ot = d["P_mismatch"]
    else
        P_or = d["P_A"]
        P_ot = d["P_B"]
    end
    true_idx = d["true_idx_A"]
    actions = haskey(d, "actionsA") ? d["actionsA"] : get(d, "obs_actions", Term[])

    G = size(P_or, 1)
    T_or = size(P_or, 2)
    T_ot = size(P_ot, 2)

    fig = Figure(size=(1200, 700))

    # --- Top: action sequence timeline ---
    ax_act = Axis(fig[1, 1:2], title="[$episode] Action Sequence",
                  xlabel="Step", ylabel="",
                  yticks=([], []))
    if !isempty(actions)
        action_names = [string(a isa Compound ? a.name : a) for a in actions]
        unique_acts = unique(action_names)
        act_cmap = Dict(a => Makie.wong_colors()[mod1(i, 7)] for (i, a) in enumerate(unique_acts))
        for (i, aname) in enumerate(action_names)
            barplot!(ax_act, [i], [1.0]; color=act_cmap[aname], gap=0)
        end
        elems = [PolyElement(color=act_cmap[a]) for a in unique_acts]
        Legend(fig[1, 3], elems, unique_acts, "Actions", framevisible=false)
    end

    ax_or = Axis(fig[2, 1:2], title="Oracle: Full Goal Posterior",
                 xlabel="Step", ylabel="P(goal)",
                 limits=(nothing, (0, 1)))
    for g in 1:G
        lbl = g <= length(goal_names) ? goal_names[g] : "Goal $g"
        c = g <= length(goal_colors) ? goal_colors[g] : :gray
        lines!(ax_or, 1:T_or, vec(view(P_or, g, :));
               color=c, linewidth=2.5, label=lbl)
    end
    axislegend(ax_or, position=:rt, framevisible=false)

    label_ot = mode == "shared_mismatch" ? "Mismatch" : "Domain B"
    ax_ot = Axis(fig[3, 1:2], title="$label_ot: Full Goal Posterior",
                 xlabel="Step", ylabel="P(goal)",
                 limits=(nothing, (0, 1)))
    for g in 1:G
        lbl = g <= length(goal_names) ? goal_names[g] : "Goal $g"
        c = g <= length(goal_colors) ? goal_colors[g] : :gray
        lines!(ax_ot, 1:T_ot, vec(view(P_ot, g, :));
               color=c, linewidth=2.5, label=lbl)
    end

    lock_t, lock_g = wrong_goal_lockin(P_ot, true_idx; threshold=0.9, hold=3)
    if lock_t <= T_ot
        vlines!(ax_ot, [lock_t], color=:red, linestyle=:dash, linewidth=1.5)
    end

    outpath = out === nothing ? joinpath(expdir, "fig_traj_posterior_$(episode).png") : out
    save(outpath, fig)
    @info "Saved trajectory+posterior figure: $outpath"
end