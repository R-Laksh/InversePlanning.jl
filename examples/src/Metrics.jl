module Metrics

using Statistics

export kldivergence, jsd, tv_dist, entropy_vec
export traj_entropy, traj_pairwise, resample_posterior
export auc_true_goal, stable_time_to_conf, stable_time_to_top1
export true_goal_rank_traj, avg_true_rank
export brier_score, nll_true, wrong_goal_lockin
export compare_posteriors, episode_metrics

const EPS = 1e-12


function kldivergence(p::AbstractVector, q::AbstractVector)
    s = 0.0
    @inbounds for i in eachindex(p, q)
        pi = p[i]
        qi = q[i]
        if pi > 0
            s += pi * log((pi + EPS) / (qi + EPS))
        end
    end
    return s
end

function jsd(p::AbstractVector, q::AbstractVector)
    m = 0.5 .* (p .+ q)
    return 0.5 * kldivergence(p, m) + 0.5 * kldivergence(q, m)
end

tv_dist(p::AbstractVector, q::AbstractVector) = 0.5 * sum(abs.(p .- q))

entropy_vec(p::AbstractVector) = -sum(p .* log.(p .+ EPS))

function traj_entropy(P::AbstractMatrix)
    T = size(P, 2)
    return [entropy_vec(view(P, :, t)) for t in 1:T]
end

function traj_pairwise(f, P::AbstractMatrix, Q::AbstractMatrix)
    T = min(size(P, 2), size(Q, 2))
    return [f(view(P, :, t), view(Q, :, t)) for t in 1:T]
end

"""
Resample a (G,T) posterior matrix onto n points in normalized time [0,1].
Each goal trajectory is linearly interpolated independently.
"""
function resample_posterior(P::AbstractMatrix; n::Int=50)
    G, T = size(P)
    if T == 1
        return repeat(P, 1, n)
    end

    x_old = collect(range(0.0, 1.0; length=T))
    x_new = collect(range(0.0, 1.0; length=n))
    out = zeros(G, n)

    for g in 1:G
        y = view(P, g, :)
        for (i, x) in enumerate(x_new)
            j = searchsortedlast(x_old, x)
            if j <= 1
                out[g, i] = y[1]
            elseif j >= T
                out[g, i] = y[end]
            else
                x1, x2 = x_old[j], x_old[j + 1]
                y1, y2 = y[j], y[j + 1]
                α = (x - x1) / (x2 - x1 + EPS)
                out[g, i] = (1 - α) * y1 + α * y2
            end
        end
    end

    out ./= (sum(out; dims=1) .+ EPS)
    return out
end

auc_true_goal(P::AbstractMatrix, true_idx::Int) = sum(view(P, true_idx, :)) / size(P, 2)

function stable_time_to_conf(P::AbstractMatrix, true_idx::Int; threshold=0.8, hold=3)
    T = size(P, 2)
    probs = view(P, true_idx, :)
    for t in 1:(T - hold + 1)
        if all(view(probs, t:(t + hold - 1)) .>= threshold)
            return t
        end
    end
    return -1
end

function stable_time_to_top1(P::AbstractMatrix, true_idx::Int; hold=3)
    T = size(P, 2)
    for t in 1:max(1, T - hold + 1)
        ok = true
        for u in t:(t + hold - 1)
            ok &= (argmax(view(P, :, u)) == true_idx)
        end
        if ok
            return t
        end
    end
    return -1
end

function true_goal_rank_traj(P::AbstractMatrix, true_idx::Int)
    T = size(P, 2)
    r = zeros(Int, T)
    for t in 1:T
        p = view(P, :, t)
        r[t] = 1 + sum(p .> p[true_idx])
    end
    return r
end

avg_true_rank(P::AbstractMatrix, true_idx::Int) = mean(true_goal_rank_traj(P, true_idx))

function brier_score(P::AbstractMatrix, true_idx::Int)
    G, T = size(P)
    total = 0.0
    for t in 1:T
        for g in 1:G
            y = (g == true_idx) ? 1.0 : 0.0
            total += (P[g, t] - y)^2
        end
    end
    return total / T
end

function nll_true(P::AbstractMatrix, true_idx::Int)
    probs = view(P, true_idx, :)
    return mean(-log.(probs .+ EPS))
end

"""
first t where some wrong goal has posterior >= threshold for `hold` consecutive steps.
Returns (t, wrong_goal_idx). If never, returns (T+1, 0).
"""
function wrong_goal_lockin(P::AbstractMatrix, true_idx::Int; threshold=0.9, hold=3)
    G, T = size(P)
    for t in 1:max(1, T - hold + 1)
        w = argmax(view(P, :, t))
        if w != true_idx
            ok = true
            for u in t:(t + hold - 1)
                ok &= (P[w, u] >= threshold)
            end
            if ok
                return (t, w)
            end
        end
    end
    return (T + 1, 0)
end

function compare_posteriors(P_oracle::AbstractMatrix, P_other::AbstractMatrix, true_idx::Int; align_n=50)
    Po = resample_posterior(P_oracle; n=align_n)
    Pm = resample_posterior(P_other; n=align_n)

    jsd_traj = traj_pairwise(jsd, Po, Pm)
    tv_traj  = traj_pairwise(tv_dist, Po, Pm)
    lock_t, lock_g = wrong_goal_lockin(P_other, true_idx; threshold=0.9, hold=3)

    return Dict(
        :auc_oracle       => auc_true_goal(P_oracle, true_idx),
        :auc_other        => auc_true_goal(P_other, true_idx),
        :ttc_oracle       => stable_time_to_conf(P_oracle, true_idx; threshold=0.8, hold=3),
        :ttc_other        => stable_time_to_conf(P_other, true_idx; threshold=0.8, hold=3),
        :top1_oracle      => stable_time_to_top1(P_oracle, true_idx; hold=3),
        :top1_other       => stable_time_to_top1(P_other, true_idx; hold=3),
        :avg_rank_oracle  => avg_true_rank(P_oracle, true_idx),
        :avg_rank_other   => avg_true_rank(P_other, true_idx),
        :mean_jsd         => mean(jsd_traj),
        :mean_tv          => mean(tv_traj),
        :brier_other      => brier_score(P_other, true_idx),
        :nll_other        => nll_true(P_other, true_idx),
        :lockin_time      => lock_t,
        :lockin_goal      => lock_g,
    )
end

const episode_metrics = compare_posteriors
end