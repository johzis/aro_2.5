# =============================================================================
#  exact.jl  --  everything that is computed without a conic relaxation:
#
#     exact(I)             exact value with the minimum over x: the scenario LP over exact_verts if the worst case is
#                          known to lie there (cases 0 and I), otherwise column-and-constraint generation with a global
#                          (SCIP) subproblem. val = certified upper bound, lb = lower bound, equal if status OPTIMAL.
#     real_cost(I, x)      real worst-case cost of a decision x (val = certified upper bound, lb)
#  Needs model.jl.
# =============================================================================

# ----- max_{v in V(u)} v'b <= 0  at a numeric u   <=>   exists w >= 0, s <= 0 : Ht(u)'w + s e1 >= b
function vdual_at!(md, I::Inst, u, b)
    w = @variable(md, [1:nq(I)], lower_bound = 0)
    s = @variable(md, upper_bound = 0)
    @constraint(md, Ht(I, u)' * w .+ s .* e1(n3(I)) .>= b)
end

# ----- scenario LP over the points S of U with fully adjustable recourse: one y per scenario
function scenario_lp(I::Inst, S)
    md = Model(length(S) > 100 ? big_lp_opt() : lp_opt())
    x = addX!(md, I)
    @variable(md, tau)
    ys = [@variable(md, [1:n2(I)]) for _ in S]
    for (k, u) in enumerate(S)
        y = ys[k]
        objfree(I) ? @constraint(md, (I.D*y)[1] <= tau) : vdual_at!(md, I, u, I.D * y .- tau .* e1(n3(I)))
        for r in I.rows
            vfree(r) ? @constraint(md, rowvec(r, x, u, y)[1] <= 0) : vdual_at!(md, I, u, rowvec(r, x, u, y))
        end
    end
    @objective(md, Min, dot(I.c, x) + tau)
    optimize!(md)
    if !has_values(md)                             # HiGHS occasionally returns no point: retry with MOSEK
        set_optimizer(md, big_lp_opt())
        optimize!(md)
    end
    return md, x
end

# ----- worst case of a fixed x (without c'x) as a global bilinear problem, the inner problem (IP) of the paper:
#   max_{u, alpha} sum_i alpha_i' M_i(x) u   s.t.  alpha_0 = (1, .), Ht(u) alpha_j <= 0, alpha >= 0, coupling.
# The multiplier of a sign constraint -y_k <= 0 enters only the k-th coupling row, with -1 and without a term in the
# objective, so it is eliminated: that coupling row becomes >= 0, and alpha_bound has to hold for the multipliers of the
# other rows only.
# SCIP can stop with SCIP_LPERROR depending on its search path, the solve is then repeated with LP scaling.
const SCIP_RETRY = [Pair{String,Any}["lp/scaling" => 2], Pair{String,Any}["lp/scaling" => 2, "randomization/randomseedshift" => 1]]
function worst_case_global(I::Inst, xval)
    t0 = time()
    for extra in vcat([Pair{String,Any}[]], SCIP_RETRY)
        try
            return worst_case_global_once(I, xval, extra)
        catch e
            occursin("SCIP_LPERROR", sprint(showerror, e)) || rethrow()
            @warn "SCIP_LPERROR with settings $(extra) after $(round(time() - t0; digits=1)) s"
        end
        remaining() > 2.0 || break
    end
    return (val=-Inf, bound=Inf, u=nothing, status="LPERROR")
end

function worst_case_global_once(I::Inst, xval, extra)
    md = Model(nlp_opt())
    for (k, v) in extra
        set_attribute(md, k, v)
    end
    d, nn3, B = n1(I) - 1, n3(I), I.alpha_bound
    G, g = I.Gt[:, 2:end], -I.Gt[:, 1]
    @variable(md, ub[1:d] >= 0)
    @constraint(md, G * ub .<= g)
    u = vcat(1.0, ub)
    if objfree(I)
        a0 = e1(nn3)
    else
        @variable(md, 0 <= a0v[1:nn3-1] <= B)
        a0 = vcat(1.0, a0v)
        @constraint(md, I.Hv * a0v .+ I.Hu * ub .<= I.h)
    end
    alph = Vector{Any}()
    ysign = falses(n2(I))                                       # coupling row k is >= 0
    for r in I.rows
        if signrow(r) > 0
            ysign[signrow(r)] = true
            push!(alph, zeros(nn3))
        elseif vfree(r)
            ah = @variable(md, lower_bound = 0, upper_bound = B)
            push!(alph, vcat(ah, zeros(nn3 - 1)))
        else
            a = @variable(md, [1:nn3], lower_bound = 0, upper_bound = B)
            # Hv abar - (h - Hu ubar) ahat <= 0   (bilinear in ubar * ahat if Hu != 0)
            @constraint(md, [q = 1:nq(I)], sum(I.Hv[q, k] * a[k+1] for k in 1:nn3-1) -
                                           I.h[q] * a[1] + sum(I.Hu[q, k] * ub[k] * a[1] for k in 1:d) <= 0)
            push!(alph, a)
        end
    end
    cpl = I.D' * a0 .+ sum(I.rows[i].B' * alph[i] for i in eachindex(I.rows))
    Pi = [i for i in eachindex(I.rows) if hasP(I.rows[i])]      # u-dependent recourse: + ahat_i P_i' u
    if !isempty(Pi)
        cpl = [cpl[k] + sum(I.rows[i].P[c, k] * alph[i][1] * ub[c-1] for i in Pi for c in Pcols(I.rows[i]);
            init=zero(QuadExpr)) for k in 1:n2(I)]
    end
    @constraint(md, [k = 1:n2(I); ysign[k]], cpl[k] >= 0)
    @constraint(md, [k = 1:n2(I); !ysign[k]], cpl[k] == 0)
    @variable(md, t)
    @constraint(md, t <= sum(alph[i]' * (Mx(I.rows[i], xval) * u) for i in eachindex(I.rows)))
    @objective(md, Max, t)
    optimize!(md)
    st = string(termination_status(md))
    has_values(md) || return (val=-Inf, bound=Inf, u=nothing, status=st)     # time limit before a first feasible point
    return (val=objective_value(md), bound=objective_bound(md), u=vcat(1.0, value.(ub)), status=st)
end

# the gap between a lower and an upper bound is closed. Without a finite upper bound (SCIP stopped before it had one) it is not
closed(lb, ub) = isfinite(lb) && isfinite(ub) && ub - lb <= 1e-5 * max(1, abs(ub))

# ----- exact value
function exact(I::Inst; tol=1e-6, maxit=1000)
    if I.exact_verts !== nothing
        md, x = scenario_lp(I, I.exact_verts)
        has_values(md) || return (val=Inf, lb=-Inf, x=nothing, status=string(termination_status(md)), info="scenario LP without solution")
        v, st = objective_value(md), termination_status(md)
        return (val=v, lb=st == MOI.OPTIMAL ? v : -Inf, x=value.(x), status=string(st),       # a lower bound only if optimal
            info="scenario LP over $(length(I.exact_verts)) points")
    end
    S = copy(I.meta[:Ustart])
    lb, ub, xbest, it = -Inf, Inf, nothing, 0
    while it < maxit && remaining() > 2.0
        it += 1
        md, x = scenario_lp(I, S)
        has_values(md) || break
        termination_status(md) == MOI.OPTIMAL && (lb = objective_value(md))      # else the value of a feasible point, no lower bound
        xv = value.(x)
        remaining() > 2.0 || break
        w = worst_case_global(I, xv)
        isfinite(w.bound) || break
        cand = dot(I.c, xv) + w.bound                  # SCIP dual bound: valid upper bound
        cand < ub && ((ub, xbest) = (cand, xv))
        (ub - lb) <= tol * max(1, abs(ub)) && break
        push!(S, w.u)
    end
    return (val=ub, lb=lb, x=xbest, status=closed(lb, ub) ? "OPTIMAL" : "GAP",
        info=@sprintf("column-and-constraint generation: %d iterations, lb %.6f, ub %.6f", it, lb, ub))
end

# ----- real worst-case cost of a decision x
function real_cost(I::Inst, xval)
    cx = dot(I.c, xval)
    if I.exact_verts !== nothing
        worst = maximum(inner_dual_lp(I, xval, u) for u in I.exact_verts)
        return (val=cx + worst, lb=cx + worst, status="OPTIMAL", info="$(length(I.exact_verts)) points")
    end
    w = worst_case_global(I, xval)
    return (val=cx + w.bound, lb=cx + w.val, status=closed(cx + w.val, cx + w.bound) ? "OPTIMAL" : "GAP",
        info="SCIP " * w.status)
end

# ----- the optimal value of the inner problem (IP) at numeric x and u: an LP over the multipliers
function inner_dual_lp(I::Inst, xval, u)
    md = Model(lp_opt())
    nn3 = n3(I)
    ub = u[2:end]
    if objfree(I)
        a0 = e1(nn3)
    else
        @variable(md, a0v[1:nn3-1] >= 0)
        a0 = vcat(1.0, a0v)
        @constraint(md, I.Hv * a0v .<= I.h .- I.Hu * ub)
    end
    alph = Vector{Any}()
    for r in I.rows
        if vfree(r)
            ah = @variable(md, lower_bound = 0)
            push!(alph, vcat(ah, zeros(nn3 - 1)))
        else
            a = @variable(md, [1:nn3], lower_bound = 0)
            @constraint(md, Ht(I, u) * a .<= 0)            # Hv abar - (h - Hu ubar) ahat <= 0
            push!(alph, a)
        end
    end
    cpl = I.D' * a0 .+ sum(I.rows[i].B' * alph[i] for i in eachindex(I.rows))
    for (i, r) in enumerate(I.rows)
        hasP(r) && (cpl = cpl .+ (r.P' * u) .* alph[i][1])   # ahat_i P_i' u
    end
    @constraint(md, cpl .== 0)
    @objective(md, Max, sum(alph[i]' * (Mx(I.rows[i], xval) * u) for i in eachindex(I.rows)))
    optimize!(md)
    st = termination_status(md)
    # unbounded multipliers: no feasible recourse at this (x, u), the worst case is +Inf
    st in (MOI.DUAL_INFEASIBLE, MOI.INFEASIBLE_OR_UNBOUNDED) && return Inf
    st == MOI.OPTIMAL || error("inner LP at a fixed u ended with $st")
    return objective_value(md)
end
