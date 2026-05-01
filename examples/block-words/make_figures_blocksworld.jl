using CSV, DataFrames, Statistics
using GLMakie
using JLD2
using PDDL

include("../src/Metrics.jl")
using .Metrics

const EX_DIR = @__DIR__
const OUT_DIR = joinpath(EX_DIR, "bw_rep_results")
const CSV_PATH = joinpath(OUT_DIR, "blocksworld_rep_mismatch_summary.csv")

df = CSV.read(CSV_PATH, DataFrame)
df.auc_drop = df.auc_oracle .- df.auc_other

# figure 1: boxplots
fig1 = Figure(size=(1100, 350))

ax1 = Axis(fig1[1, 1], title="AUC(true goal)", ylabel="AUC")
boxplot!(ax1, fill(1, nrow(df)), df.auc_oracle)
boxplot!(ax1, fill(2, nrow(df)), df.auc_other)
ax1.xticks = ([1, 2], ["Oracle", "Mismatch"])

ax2 = Axis(fig1[1, 2], title="Stable TTC", ylabel="Timesteps")
boxplot!(ax2, fill(1, nrow(df)), df.ttc_oracle)
boxplot!(ax2, fill(2, nrow(df)), df.ttc_other)
ax2.xticks = ([1, 2], ["Oracle", "Mismatch"])

ax3 = Axis(fig1[1, 3], title="Mean JSD", ylabel="JSD")
boxplot!(ax3, fill(1, nrow(df)), df.mean_jsd)
ax3.xticks = ([1], ["Oracle vs Mismatch"])

save(joinpath(OUT_DIR, "blocksworld_boxplots.png"), fig1)

# figure 2: JSD vs AUC drop
fig2 = Figure(size=(600, 450))
ax = Axis(
    fig2[1, 1],
    title = "Mismatch severity vs performance drop",
    xlabel = "Mean trajectory JSD",
    ylabel = "AUC drop (Oracle - Mismatch)"
)

scatter!(ax, df.mean_jsd, df.auc_drop, markersize=14)
for r in eachrow(df)
    text!(ax, r.mean_jsd, r.auc_drop, text=r.episode, align=(:left, :bottom), fontsize=10)
end

save(joinpath(OUT_DIR, "blocksworld_scatter.png"), fig2)

println("Saved:")
println("  ", joinpath(OUT_DIR, "blocksworld_boxplots.png"))
println("  ", joinpath(OUT_DIR, "blocksworld_scatter.png"))

# figure 3: trajectory with full posterior
function fig_trajectory_with_posteriors(expdir, episode;
        goal_names=String[],
        goal_colors=Makie.wong_colors(),
        mode="paired_isomorphic",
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

    if isempty(goal_names)
        goal_names = ["Goal $g" for g in 1:G]
    end

    fig = Figure(size=(1200, 700))

    # --- Top: action sequence ---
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

    ax_or = Axis(fig[2, 1:2], title="Domain A: Full Goal Posterior",
                 xlabel="Step", ylabel="P(goal)",
                 limits=(nothing, (0, 1)))
    for g in 1:G
        lbl = g <= length(goal_names) ? goal_names[g] : "Goal $g"
        c = goal_colors[mod1(g, length(goal_colors))]
        lines!(ax_or, 1:T_or, vec(view(P_or, g, :));
               color=c, linewidth=2.5, label=lbl)
    end
    axislegend(ax_or, position=:rt, framevisible=false)

    ax_ot = Axis(fig[3, 1:2], title="Domain B: Full Goal Posterior",
                 xlabel="Step", ylabel="P(goal)",
                 limits=(nothing, (0, 1)))
    for g in 1:G
        lbl = g <= length(goal_names) ? goal_names[g] : "Goal $g"
        c = goal_colors[mod1(g, length(goal_colors))]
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
