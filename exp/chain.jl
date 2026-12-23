# =============================================================================
#  chain.jl  --  the bounds from constant recourses for all x at once, and the greedy hub chains.
#
#     bounds(I, L)              the bounds for all x in X: Lambda(X, y') on the sum of the weights from one constant
#                               recourse y', the single bounds Lambda_i(X, y'_i) from one constant recourse per row,
#                               Lambda_Sigma = min(Lambda(X, y'), sum_i Lambda_i), and the radius r of the trace bound
#                               for the reduced vector (radius_of). Linear programs only.
#     chain(emit, I, L; ...)    one greedy chain of the hub hierarchy: level 0 is the sparse relaxation (with the trace
#                               bound), every level adds the branch whose hub gives the smallest value, the last level is
#                               the dense lift
#  Every conic program is built by relax.jl. All programs minimise over x.
#  Needs model.jl, relax.jl.
# =============================================================================

# ----- bounding boxes of ubar over U and of vbar over G: centres, half widths, squared radii
function gmax_lin(I::Inst, a, b)                            # max a'ubar + b'vbar over G
    m1, nn3 = n1(I), n3(I)
    Gm, g = I.Gt[:, 2:end], -I.Gt[:, 1]
    md = Model(lp_opt())
    @variable(md, ub[1:m1-1] >= 0)
    @variable(md, vb[1:nn3-1] >= 0)
    @constraint(md, Gm * ub .<= g)
    nq(I) > 0 && @constraint(md, I.Hv * vb .+ I.Hu * ub .<= I.h)
    @objective(md, Max, dot(a, ub) + (nn3 > 1 ? dot(b, vb) : 0.0))
    optimize!(md)
    return objective_value(md)
end

function body_boxes(I::Inst)
    du, dv = n1(I) - 1, n3(I) - 1
    unit(n, k) = (e = zeros(n); e[k] = 1.0; e)
    ulo = Float64[-gmax_lin(I, -unit(du, k), zeros(dv)) for k in 1:du]
    uhi = Float64[gmax_lin(I, unit(du, k), zeros(dv)) for k in 1:du]
    vlo = Float64[-gmax_lin(I, zeros(du), -unit(dv, k)) for k in 1:dv]
    vhi = Float64[gmax_lin(I, zeros(du), unit(dv, k)) for k in 1:dv]
    cU, hwU = (ulo .+ uhi) ./ 2, (uhi .- ulo) ./ 2
    cV, hwV = (vlo .+ vhi) ./ 2, (vhi .- vlo) ./ 2
    # RU2, RV2: bounds on ||u||^2 and ||v||^2 over G with the homogenising 1, for the radius of the trace bound
    # u2: the largest square of every coordinate of ubar
    u2 = max.(abs.(ulo), abs.(uhi)) .^ 2
    return (cU=cU, hwU=hwU, RU2c=sum(abs2, hwU), cV=cV, RV2c=sum(abs2, hwV), u2=u2,
        RU2=1 + sum(u2; init=0.0), RV2=1 + sum(abs2, max.(abs.(vlo), abs.(vhi))))
end
# The boxes of an instance that dropped coordinates of u: those of the instance in all coordinates (I.meta[:full]),
# restricted to the coordinates that are left.
function kept_boxes(I::Inst)
    haskey(I.meta, :full) || return body_boxes(I)
    bx = body_boxes(I.meta[:full])
    k = I.meta[:keep][2:end] .- 1
    return merge(bx, (cU=bx.cU[k], hwU=bx.hwU[k], RU2c=sum(abs2, bx.hwU[k]), u2=bx.u2[k], RU2=1 + sum(bx.u2[k]; init=0.0)))
end

# ----- the radius of the reduced vector: a bound on its squared norm at every optimal solution of (IP), for all x in X.
# At an optimal solution (u, v) with the products f_j = vhat_j ubar,
#     |(vhat_j, vbar_j, f_j)|^2 = vhat_j^2 (|v_j / vhat_j|^2 + sum over the columns c of f_j of ubar_c^2) <= w_j vhat_j^2,
#     w_j = (RV2 if branch j has vbar_j, else 1) + sum over the columns c of f_j of max ubar_c^2,
# as v_j / vhat_j lies in V(u). For the objective vhat_0 = 1. For the rows, sum_j vhat_j <= Lcom and vhat_j >= 0 give
# sum_j w_j vhat_j^2 <= max_j w_j Lcom^2, and vhat_j <= Lami_j gives sum_j w_j vhat_j^2 <= sum_j w_j Lami_j^2.
# RU2 = 1 + the sum over the coordinates of u that are kept.
function radius_of(L::Layout, bx, Lcom, Lami)
    w = [(length(b.a) > 1 ? bx.RV2 : 1.0) + sum(bx.u2[c-1] for c in b.fc; init=0.0) for b in L.br]
    wr = w[2:end]
    return bx.RU2 + w[1] + min(maximum(wr) * Lcom^2, sum(wr .* Lami .^ 2))
end

# ----- the fixed feasible point (u0, v0) of (IP): multipliers at u0 that maximise min_{x in X} theta(x, u0, v)
function level_point(I::Inst, u0)
    md = Model(lp_opt())
    nn3 = n3(I)
    if objfree(I)
        a0 = e1(nn3)
    else
        @variable(md, a0v[1:nn3-1] >= 0)
        @constraint(md, I.Hv * a0v .<= I.h .- I.Hu * u0[2:end])
        a0 = vcat(1.0, a0v)
    end
    alph = Vector{Any}()
    for r in I.rows
        if vfree(r)
            ah = @variable(md, lower_bound = 0)
            push!(alph, vcat(ah, zeros(nn3 - 1)))
        else
            a = @variable(md, [1:nn3], lower_bound = 0)
            @constraint(md, Ht(I, u0) * a .<= 0)
            push!(alph, a)
        end
    end
    cpl = I.D' * a0 .+ sum(I.rows[i].B' * alph[i] for i in eachindex(I.rows))
    for (i, r) in enumerate(I.rows)
        hasP(r) && (cpl = cpl .+ (r.P' * u0) .* alph[i][1])
    end
    @constraint(md, cpl .== 0)
    np = size(I.Ax, 1)
    @variable(md, piv[1:np] >= 0)
    @variable(md, zlo[1:nx(I)] >= 0)
    @variable(md, zhi[1:nx(I)] >= 0)
    g = [I.c[l] + sum((alph[i]' * (A * u0) for (i, r) in enumerate(I.rows) for (ll, A) in r.A if ll == l); init=AffExpr(0.0)) for l in 1:nx(I)]
    @constraint(md, [l = 1:nx(I)], (np > 0 ? sum(I.Ax[k, l] * piv[k] for k in 1:np) : 0.0) + zlo[l] - zhi[l] == g[l])
    @objective(md, Max, sum(alph[i]' * (I.rows[i].C * u0) for i in eachindex(I.rows)) + (np > 0 ? dot(I.bx, piv) : 0.0) +
                        dot(I.xlo, zlo) - dot(I.xhi, zhi))
    optimize!(md)
    termination_status(md) == MOI.OPTIMAL || return (val=-Inf, alph=nothing)
    return (val=objective_value(md), alph=[[numval(v) for v in a] for a in alph])
end

# theta(x, u0, alpha) as an affine function of x: constant and coefficients (with c)
function level_theta(I::Inst, u0, alph)
    c0 = sum(alph[i]' * (r.C * u0) for (i, r) in enumerate(I.rows))
    cl = [I.c[l] + sum((alph[i]' * (A * u0) for (i, r) in enumerate(I.rows) for (ll, A) in r.A if ll == l); init=0.0) for l in 1:nx(I)]
    return c0, cl
end

# ----- the bounds from constant recourses for all x. A constant recourse y makes every row affine in (ubar, vbar):
#     l_i(x, u, v, y) = M_i(x)[1,1] + B_i[1,:]'y + (M_i(x)[1,2:] + P_i y)'ubar + (M_i(x)[2:,1] + B_i y)'vbar,
# with the margin eps_i(y) = -max over X x G of l_i and alpha(y) = max of l_0, the objective. For fixed (u, v) l_i is affine
# in x, so its maximum over X x G is the largest of the maxima over G at the vertices of X. l_i reads only the few x_l of
# its own row, so the vertices of the projection of X onto these x_l are enough (row_matrices).
# alpha(x, y) - L(x) is maximised over X as a whole (at most alpha(X, y) - L(X)).

# the vertices of the projection of X = {xlo <= x <= xhi, Ax x >= bx} onto the coordinates S. The projection is
# {x_S in its box : Ax[k, S] x_S >= bx[k] - (largest value of the other coordinates in row k)}, which is exact if one choice
# of the other coordinates attains all these largest values at once, i.e. if no coordinate outside S has coefficients
# of both signs in Ax. This holds in all problems (checked).
function x_vertices(I::Inst, S::Vector{Int})
    lo, hi, n = I.xlo[S], I.xhi[S], length(S)
    R, q = Vector{Vector{Float64}}(), Float64[]
    for l in setdiff(1:nx(I), S)
        any(>(0), I.Ax[:, l]) && any(<(0), I.Ax[:, l]) && error("the projection of X onto the x of a row is not covered")
    end
    for k in eachindex(I.bx)
        rhs = I.bx[k] - sum((max(I.Ax[k, l] * I.xlo[l], I.Ax[k, l] * I.xhi[l]) for l in setdiff(1:nx(I), S)); init=0.0)
        a = I.Ax[k, S]
        nz = findall(!iszero, a)
        if length(nz) == 1                          # a bound of one coordinate
            j = nz[1]
            a[j] > 0 ? (lo[j] = max(lo[j], rhs / a[j])) : (hi[j] = min(hi[j], rhs / a[j]))
        elseif !isempty(nz)
            push!(R, a); push!(q, rhs)
        end
    end
    isempty(R) && return vec([collect(Float64, t) for t in Iterators.product([lo[j] == hi[j] ? (lo[j],) : (lo[j], hi[j]) for j in 1:n]...)])
    E = Matrix{Float64}(LinearAlgebra.I, n, n)
    A = vcat(E, -E, reduce(vcat, [r' for r in R]))     # A x >= b
    b = vcat(lo, -hi, q)
    V = Vector{Vector{Float64}}()
    for T in combos(length(b), n)
        M = A[T, :]
        abs(det(M)) > 1e-9 || continue
        v = M \ b[T]
        all(A * v .>= b .- 1e-9 .* max.(1.0, abs.(b))) && !any(w -> maximum(abs, w .- v) <= 1e-9 * max(1.0, maximum(abs, v)), V) && push!(V, v)
    end
    return V
end

# for every row i the matrices M_i(x) at these vertices. A matrix is left out if another one is at least as large on all of
# G (one linear program over G), it then never attains the maximum, for any recourse and any margin.
function row_matrices(I::Inst)
    Mb = Vector{Vector{Matrix{Float64}}}()
    for r in I.rows
        S = sort(unique([l for (l, A) in r.A if any(!iszero, A)]))
        if isempty(S)
            push!(Mb, [copy(r.C)])
            continue
        end
        Ms = unique([r.C .+ sum(v[t] .* sum(A for (l, A) in r.A if l == S[t]) for t in eachindex(S)) for v in x_vertices(I, S)])
        any(any(!iszero, M[2:end, 2:end]) for M in Ms) && error("a row with products of ubar and vbar is not affine in (u, v)")
        top(D) = D[1, 1] + gmax_lin(I, D[1, 2:end], D[2:end, 1])           # max over G of the row with the matrix D
        keep = trues(length(Ms))
        for a in eachindex(Ms), b in eachindex(Ms)
            a != b && keep[a] && keep[b] && top(Ms[a] .- Ms[b]) <= -1e-6 && (keep[a] = false)
        end
        push!(Mb, Ms[keep])
    end
    return Mb
end

# the fixed feasible point (u0, v0) of (IP), the best over the first 64 start points: L(X) = min_x theta(x, u0, v0),
# and K = max_x [c'x - theta(x, u0, v0)], the part of alpha - L that depends on x
function level_gap(I::Inst)
    U0 = haskey(I.meta, :Ustart) ? I.meta[:Ustart] : I.exact_verts
    U0 = length(U0) <= 64 ? U0 : U0[1:64]
    best = (val=-Inf, u0=nothing, alph=nothing)
    for u0 in U0
        lp = level_point(I, u0)
        lp.val > best.val && (best = (val=lp.val, u0=u0, alph=lp.alph))
    end
    c0, cl = level_theta(I, best.u0, best.alph)
    md = Model(lp_opt())
    x = addX!(md, I)
    @objective(md, Max, dot(I.c .- cl, x))
    optimize!(md)
    return (L=best.val, K=objective_value(md) - c0)
end

# the smallest bound (alpha - L) / margin over all constant recourses y, as one linear program: with t = 1 / margin
# and z = t y the ratio is K t + d, where d bounds the objective row at z, and every row reads
#     t M_i[1,1] + B_i[1,:]'z + max_G ((t M_i[1,2:] + P_i z)'ubar + (t M_i[2:,1] + B_i z)'vbar) <= -1   (or <= 0).
# The maxima over G = {Gm ubar <= g, Hu ubar + Hv vbar <= h, >= 0} are dualised. t = 0 is allowed, so the value is the
# infimum of the ratio also where it is only approached for |y| -> infinity (then the bound still holds, as every
# ratio is a bound). row = 0: all rows get the margin (Lambda), row = i: row i gets the margin and the other rows stay
# feasible (Lambda_i). The sign constraints -y_k <= 0 are rows like the others, with the margin y_k. Inf if no recourse
# qualifies: the program must have a feasible point with t > 0, i.e. a finite y, since only then its points with t = 0
# are limits of such recourses.
# tmax = true returns a feasible point with the largest t <= 1 instead (used for this check).
function ratio_lp(I::Inst, Mb, K, row; tmax::Bool=false)
    Gm, g = I.Gt[:, 2:end], -I.Gt[:, 1]
    md = Model(lp_opt())
    @variable(md, t >= 0)
    @variable(md, z[1:n2(I)])
    @variable(md, d)
    function robust!(cst, a, b, rhs)                            # cst + max_G (a'ubar + b'vbar) <= rhs
        p = @variable(md, [1:size(Gm, 1)], lower_bound = 0)
        s = @variable(md, [1:nq(I)], lower_bound = 0)
        @constraint(md, Gm' * p .+ (nq(I) > 0 ? I.Hu' * s : zeros(size(Gm, 2))) .>= a)
        n3(I) > 1 && @constraint(md, I.Hv' * s .>= b)
        @constraint(md, cst + dot(g, p) + (nq(I) > 0 ? dot(I.h, s) : 0.0) <= rhs)
    end
    for (k, r) in enumerate(I.rows), M in Mb[k]
        robust!(t * M[1, 1] + r.B[1, :]' * z, t .* M[1, 2:end] .+ r.P[2:end, :] * z, t .* M[2:end, 1] .+ r.B[2:end, :] * z,
            (row == 0 || row == k) ? -1.0 : 0.0)
    end
    robust!(I.D[1, :]' * z, zeros(n1(I) - 1), I.D[2:end, :] * z, d)      # the objective without c'x
    if tmax
        @constraint(md, t <= 1)
        @objective(md, Max, t)
    else
        @objective(md, Min, K * t + d)
    end
    optimize!(md)
    termination_status(md) == MOI.OPTIMAL || return (lam=Inf, t=NaN)
    o = (lam=K * value(t) + value(d), t=value(t))
    (tmax || o.t > 1e-9) && return o
    p = ratio_lp(I, Mb, K, row; tmax=true)                      # the infimum is not attained: is there a finite y at all?
    return (isnan(p.t) || p.t <= 1e-9) ? (lam=Inf, t=NaN) : o
end

# ----- Lambda(X, y'), the Lambda_i(X, y'_i) and the radius for all x (no knowledge of the exact solution). Lambda and the
# Lambda_i belong to the problem and are computed in all coordinates of u, the radius is that of the reduced vector.
# rows: the data of the rows of the refined formulation, see refined_rows! in relax.jl.
function bounds(I::Inst, L::Layout)
    F = get(I.meta, :full, I)
    bx = kept_boxes(I)
    Mb = row_matrices(F)
    lg = level_gap(F)
    up(v) = v * (1 + 1e-6) + 1e-9                               # covers the solver tolerance
    com = ratio_lp(F, Mb, lg.K, 0)                              # one recourse for all rows
    one = [ratio_lp(F, Mb, lg.K, i) for i in eachindex(F.rows)] # one recourse per row
    Lami = [up(max(o.lam, 0.0)) for o in one]
    Lcom = up(max(com.lam, 0.0))
    Lam = min(Lcom, sum(Lami))                                  # bound on the sum of the weights, for (Lambda_Sigma)
    return (Lam=Lam, r=radius_of(L, bx, Lcom, Lami), rows=(cU=bx.cU, hwU=bx.hwU, RU2c=bx.RU2c, cV=bx.cV, RV2c=bx.RV2c, Lami=Lami, Lam=Lam),
        info=@sprintf("Lambda with one recourse for all rows %.6g, Lambda_i: %s", com.lam, join([@sprintf("%.6g", v) for v in Lami], " ")))
end

# ----- greedy chain. emit(quantity, p, hub, k, h, status, info) writes one result row.
# A value is certified only if it is not below the exact value vopt (-Inf if unknown) and not above the certified level
# before (the levels are nested).
function nesting(val, vopt, prev)
    tol = 1e-4 * max(1.0, abs(val))
    return val < vopt - tol ? "BELOW_EXACT" : val > prev + tol ? "ABOVE_PREVIOUS" : ""
end

# With vstop (the dense value) the chain ends at the first certified level within 0.1 % of vstop, level 0 included.
function chain(emit, I::Inst, L::Layout; r=nothing, rows=nothing, vopt=-Inf, tl=300.0, budget=1200.0, vstop=nothing)
    solve(G) = limited(() -> relax(I; hub=G, r=r, rows=rows, L=L), tl)
    t0, G, prev, h = time(), Int[], Inf, solve(Int[])
    for p in 0:length(L.br)
        st = h === nothing ? "FAILED" : h.status
        if st == "OPTIMAL"
            why = nesting(h.val, vopt, prev)
            isempty(why) ? (prev = h.val) : (st = "UNCERTIFIED($why)")
        end
        emit("stage", p, G, nothing, h, st, h === nothing ? "" : h.info)
        p == length(L.br) && return
        st == "OPTIMAL" && vstop !== nothing && h.val <= vstop + 1e-3 * abs(vstop) &&
            return emit("stop", p, G, nothing, nothing, "STOP", "within 0.1 % of the dense value")
        time() - t0 > budget && return emit("stop", p, G, nothing, nothing, "STOP", "time budget")
        cands = Dict{Int,Any}()
        for k in branches(L)
            (k in G || time() - t0 > budget) && continue
            hc = solve(vcat(G, k))
            stc = hc === nothing ? "FAILED" : hc.status
            stc == "OPTIMAL" && !isempty(nesting(hc.val, vopt, prev)) && (stc = "UNCERTIFIED(NESTING)")
            emit("cand", p + 1, G, k, hc, stc, hc === nothing ? "" : hc.info)
            stc == "OPTIMAL" && (cands[k] = hc)
        end
        isempty(cands) && return emit("stop", p, G, nothing, nothing, "STOP", "no certified candidate")
        vmin = minimum(c.val for c in values(cands))
        j = minimum(k for (k, c) in cands if c.val <= vmin + 1e-6 * max(1.0, abs(vmin)))   # smallest value, ties by index
        G = vcat(G, j)
        h = cands[j]
    end
end
