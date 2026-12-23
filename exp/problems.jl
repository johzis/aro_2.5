# =============================================================================
#  problems.jl  --  the three problems of the experiments section, in the form of model.jl. All data is fixed.
#
#     instance(problem, size, case)                 the instance in the coordinates of the model
#     twostage_model(problem, size, case)           its two-stage ARO model, which ignores the second-stage uncertainty:
#                                                   the case 0 problem for the newsvendor and the temporal network, the
#                                                   instance with V(u) replaced by the point without deviations for
#                                                   Valentine
#
#  problem = "valentine" (size n = 3..6: n farms and n stores), "newsvendor" (size J = 3..6 products, budget ceil(J/2)),
#  "temporal" (size s = 2..5 stages). case = "0" (no second-stage uncertainty), "I", "IV".
#  Case 0 of the newsvendor and of the temporal network is the example of Xu and Burer (2018) itself.
#  Needs model.jl.
# =============================================================================
include(joinpath(@__DIR__, "data_valentine.jl"))

const CASES = ("0", "I", "IV")
# the two switches: theta > 0 lets V(u) depend on u, delta > 0 the recourse coefficients. Both are on in case IV only.
switches(case, theta_on, delta_on) = case == "IV" ? (theta_on, delta_on) : (0.0, 0.0)

# =============================================================================
#  Coordinates of u that do not enter the problem
# =============================================================================
# coordinates of u (indices in 2:n1) that enter neither a row, nor V(u), nor a recourse coefficient. Dropping them
# does not change the problem and makes the lift smaller.
function dead_u(I::Inst)
    used = falses(n1(I))
    used[1] = true
    for r in I.rows
        used .|= vec(any(!iszero, r.C; dims=1)) .| vec(any(!iszero, r.P; dims=2))
        for (_, A) in r.A
            used .|= vec(any(!iszero, A; dims=1))
        end
    end
    used[2:end] .|= vec(any(!iszero, I.Hu; dims=1))
    changed = true                                 # a row of U that mixes dead and used coordinates keeps them alive
    while changed
        changed = false
        for i in 1:size(I.Gt, 1)
            s = [k for k in 2:n1(I) if I.Gt[i, k] != 0]
            if any(used[s]) && !all(used[s])
                used[s] .= true
                changed = true
            end
        end
    end
    return [k for k in 2:n1(I) if !used[k]]
end

function drop_dead_u(I::Inst)
    drop = dead_u(I)
    isempty(drop) && return I
    keep = setdiff(1:n1(I), drop)
    rowsG = [i for i in 1:size(I.Gt, 1) if all(iszero, I.Gt[i, drop])]
    rows = [Row(r.C[:, keep], [(l, A[:, keep]) for (l, A) in r.A], r.B, r.P[keep, :]) for r in I.rows]
    cut(vs) = unique([v[keep] for v in vs])
    meta = copy(I.meta)
    meta[:Ustart] = cut(meta[:Ustart])
    meta[:full] = I                                          # the instance in all coordinates of u (bounds in chain.jl)
    meta[:keep] = keep
    return Inst(I.name, I.c, I.xlo, I.xhi, I.Ax, I.bx, I.Gt[rowsG, keep], I.Hv, I.Hu[:, keep[2:end].-1], I.h, I.D,
        rows, I.exact_verts === nothing ? nothing : cut(I.exact_verts), I.alpha_bound, meta)
end

# =============================================================================
#  The sign constraints of the recourse as rows
# =============================================================================
# the constraints -y_k <= 0, k = 1..n_y: rows without u, v and x (C = 0, B[1,k] = -1, no P). They are counted in m, and
# every one has its own multiplier, block and branch like every other row.
function sign_rows(n1_, n3_, n2_)
    return map(1:n2_) do k
        B = zeros(n3_, n2_)
        B[1, k] = -1.0
        Row(zeros(n3_, n1_), Tuple{Int,Matrix{Float64}}[], B)
    end
end

# =============================================================================
#  Valentine's Day problem: nF farms, nS stores, ship orders x, air freight y^E, unmet demand z at cost M.
#     u = (1, ubar_1..nS (forecast), sigma_1..nS (unreliability), q_1..nF (quality score))
#     v = (1, d_1..nS (shifted demand deviation), l_1..nF (spoilage deviation))
#     x = (x_fs),  y = (y^E_fs, z_s)
#  theta > 0 (case IV): V(u) depends on sigma and q. delta > 0 (case IV): spoilage delta q_f is predicted, the
#  replacement uses farm capacity. X = {x >= 0 : sum_s x_fs <= (1 - eta) C_f}.
# =============================================================================
const VALENTINE = (mu=0.4, lbar=0.2, sbar=0.5, qbar=0.3, theta_on=0.5, delta_on=0.2, eta=0.05)

# vertices of {lo <= z <= hi, 1'z = S}: all coordinates at a bound except at most one
function box_sum_vertices(lo, hi, S; tol=1e-9)
    n = length(lo)
    out = Vector{Vector{Float64}}()
    for k in 0:n                                   # k = free coordinate (0: none)
        others = [i for i in 1:n if i != k]
        for bits in 0:(2^length(others)-1)
            z = zeros(n)
            for (t, i) in enumerate(others)
                z[i] = (bits >> (t - 1)) & 1 == 1 ? hi[i] : lo[i]
            end
            if k == 0
                abs(sum(z) - S) <= tol || continue
            else
                z[k] = S - sum(z)
                (lo[k] - tol <= z[k] <= hi[k] + tol) || continue
            end
            any(norm(z - w) < 1e-7 for w in out) || push!(out, z)
        end
    end
    return out
end

# nominal = true: V(u) is the point without deviations (case 0 and the two-stage model)
function valentine(n::Int, case::String; nominal::Bool=false)
    nF = nS = n
    d = merge(VALENTINE_DATA[n], VALENTINE)
    p, cs, a, d0, d1, gam, Cf, M, sbar, qbar, eta = d.p, d.cs, d.a, d.d0, d.d1, d.gam, d.Cf, d.M, d.sbar, d.qbar, d.eta
    nominal = nominal || case == "0"
    theta, delta = switches(case, d.theta_on, d.delta_on)
    kap, mu, lbar = d.kap, d.mu, d.lbar
    nominal && ((kap, mu, lbar) = (0.0, 0.0, delta * qbar))      # V = {nominal point}
    n1_ = 1 + 2nS + nF
    iu(s) = 1 + s
    isg(s) = 1 + nS + s
    iq(f) = 1 + 2nS + f
    n3_ = 1 + nS + nF
    id(s) = 1 + s
    il(f) = 1 + nS + f
    ix(f, s) = (f - 1) * nS + s
    nx_ = nF * nS
    iy(f, s) = (f - 1) * nS + s
    iz(s) = nF * nS + s
    n2_ = nF * nS + nS
    # U: rows Gt u <= 0
    G = Vector{Vector{Float64}}()
    row() = zeros(n1_)
    for s in 1:nS
        g = row(); g[1] = d0[s]; g[iu(s)] = -1; push!(G, g)        # ubar_s >= d0_s
        g = row(); g[1] = -d1[s]; g[iu(s)] = 1; push!(G, g)        # ubar_s <= d1_s
        g = row(); g[1] = -1; g[isg(s)] = 1; push!(G, g)           # sigma_s <= 1
    end
    for f in 1:nF
        g = row(); g[1] = -1; g[iq(f)] = 1; push!(G, g)            # q_f <= 1
    end
    g = row(); g[1] = -gam; g[iu.(1:nS)] .= 1; push!(G, g); push!(G, -g)          # 1'ubar = gamma
    g = row(); g[1] = -nS * sbar; g[isg.(1:nS)] .= 1; push!(G, g); push!(G, -g)   # mean sigma
    g = row(); g[1] = -nF * qbar; g[iq.(1:nF)] .= 1; push!(G, g); push!(G, -g)    # mean q
    Gt = reduce(vcat, [g' for g in G])
    # V(u): Hv vbar + Hu ubar <= h   (vbar = (d, l), ubar = (ubar, sigma, q))
    Hv, Hu, h = Vector{Vector{Float64}}(), Vector{Vector{Float64}}(), Float64[]
    addv!(hv, hu, hh) = (push!(Hv, hv); push!(Hu, hu); push!(h, hh))
    zv() = zeros(n3_ - 1)
    zu() = zeros(n1_ - 1)
    for s in 1:nS                                   # d_s <= 2 kap (1 - theta + theta sigma_s)
        hv = zv(); hv[id(s)-1] = 1
        hu = zu(); hu[isg(s)-1] = -2kap * theta
        addv!(hv, hu, 2kap * (1 - theta))
    end
    dm = nS * kap * (1 - theta + theta * sbar)      # 1'd = shifted mean 0
    hv = zv(); hv[id.(1:nS).-1] .= 1
    addv!(hv, zu(), dm); addv!(-hv, zu(), -dm)
    for f in 1:nF                                   # l_f <= mu (1 - theta + theta q_f)
        hv = zv(); hv[il(f)-1] = 1
        hu = zu(); hu[iq(f)-1] = -mu * theta
        addv!(hv, hu, mu * (1 - theta))
    end
    lm = nF * (lbar - delta * qbar)                 # 1'l = nF (lbar - delta qbar)
    hv = zv(); hv[il.(1:nF).-1] .= 1
    addv!(hv, zu(), lm); addv!(-hv, zu(), -lm)
    # objective
    c = [p[f] + cs[f, s] for f in 1:nF for s in 1:nS]
    D = zeros(n3_, n2_)
    for f in 1:nF, s in 1:nS
        D[1, iy(f, s)] = p[f] + a[f, s]
    end
    for s in 1:nS
        D[1, iz(s)] = M
    end
    rows = Row[]
    # store rows: ubar_s - kap(1-theta) - kap theta sigma_s + d_s
    #   - sum_f (1 - delta q_f - l_f) x_fs - sum_f (1 - l_f) y_fs - z_s <= 0
    for s in 1:nS
        C = zeros(n3_, n1_)
        C[1, iu(s)] = 1
        C[1, 1] = -kap * (1 - theta)
        C[1, isg(s)] = -kap * theta
        C[id(s), 1] = 1
        A = Tuple{Int,Matrix{Float64}}[]
        B = zeros(n3_, n2_)
        for f in 1:nF
            Af = zeros(n3_, n1_)
            Af[1, 1] = -1
            Af[1, iq(f)] = delta
            Af[il(f), 1] = 1
            push!(A, (ix(f, s), Af))
            B[1, iy(f, s)] = -1
            B[il(f), iy(f, s)] = 1
        end
        B[1, iz(s)] = -1
        push!(rows, Row(C, A, B))
    end
    # farm rows: sum_s x_fs + sum_s (1 + delta q_f) y_fs - C_f <= 0
    for f in 1:nF
        C = zeros(n3_, n1_)
        C[1, 1] = -Cf[f]
        A = Tuple{Int,Matrix{Float64}}[]
        B = zeros(n3_, n2_)
        P = zeros(n1_, n2_)
        for s in 1:nS
            Af = zeros(n3_, n1_)
            Af[1, 1] = 1
            push!(A, (ix(f, s), Af))
            B[1, iy(f, s)] = 1
            P[iq(f), iy(f, s)] = delta
        end
        push!(rows, Row(C, A, B, P))
    end
    append!(rows, sign_rows(n1_, n3_, n2_))
    xhi = [(1 - eta) * Cf[f] for f in 1:nF for s in 1:nS]
    Ax = zeros(nF, nx_)
    for f in 1:nF, s in 1:nS
        Ax[f, ix(f, s)] = -1
    end
    bx = -(1 - eta) .* Cf
    # vertices of the forecast part (sigma, q at their means): the worst case lies there if V and the recourse are fixed
    uverts = [vcat(1.0, ub, fill(sbar, nS), fill(qbar, nF)) for ub in box_sum_vertices(d0, d1, gam)]
    meta = Dict{Symbol,Any}(:rball => 1e6, :Ustart => uverts)
    I = Inst("Valentine $(nF)x$(nS) case $(case)" * (nominal && case != "0" ? " nominal" : ""),
        c, zeros(nx_), xhi, Ax, bx,
        Gt, reduce(vcat, [r' for r in Hv]), reduce(vcat, [r' for r in Hu]), h, D, rows,
        (case == "I" || (nominal && delta == 0)) ? uverts : nothing, 4M * max(1.0, 2kap), meta)
    return drop_dead_u(I)
end

# =============================================================================
#  Newsvendor. Case 0: the multi-item newsvendor of Xu and Burer (2018), Section 5.2, in minimisation form,
#     min_{x >= 0} c'x + max_{xi in Xi} sum_j t_j,  t_j >= -(r_j - s_j) xi_j - s_j x_j,  t_j >= p_j xi_j - (r_j + p_j) x_j,
#     Xi = {xi_j = xibar_j + xihat_j sum_{k in {j, j+1}} (zeta+_k - zeta-_k), zeta+_j + zeta-_j <= 1, sum = Gamma},
#  with u = (1, zeta+, zeta-).
#  Cases I and IV: express orders f_j (unit cost e_j) and uncertain end-of-day prices. After the demand is known the vendor
#  decides sales q, leftover o, unmet demand b and express orders f, then the salvage price s_j - shat_j w_j and the
#  shortage cost p_j + phat_j v_j are revealed,
#     q_j <= xi_j(u),   q_j + o_j <= x_j + (1 - delta zeta+_j) f_j,   xi_j(u) - q_j <= b_j,
#     V(u) = {v, w >= 0 : v_j <= 1 - theta + theta zeta+_j,  w_j <= 1 - theta + theta zeta-_j,  sum_j (v_j + w_j) <= GammaV},
#  with y = (q, o, b, f) and v = (1, v, w).
# =============================================================================
# Items 1-3 are those of Xu and Burer (2018), the others were drawn once and written out. An instance uses the first J.
const NV_ITEMS = (r=fill(80.0, 6),
    c=[70.0, 50.0, 20.0, 60.0, 40.0, 30.0],
    s=[20.0, 15.0, 10.0, 18.0, 12.0, 10.0],
    p=[60.0, 60.0, 50.0, 55.0, 60.0, 50.0],
    xibar=[80.0, 80.0, 60.0, 70.0, 90.0, 60.0],
    xihat=[30.0, 30.0, 20.0, 25.0, 30.0, 20.0])
const NV_SWITCH = (theta_on=0.5, delta_on=0.2)
nv_budget(J::Int) = cld(J, 2)
function nv_data(J::Int)
    d = (; (k => getfield(NV_ITEMS, k)[1:J] for k in keys(NV_ITEMS))..., Gamma=float(nv_budget(J)))
    return merge(d, (e=d.r .+ 1.25 .* d.p, shat=copy(d.s), phat=d.p ./ 2, GammaV=d.Gamma))
end

# vertices of U = {zeta+, zeta- >= 0, zeta+_j + zeta-_j <= 1, sum = Gamma}: Gamma items at +1 or -1
function budget_vertices(J::Int, k::Int)
    out = Vector{Vector{Float64}}()
    for S in combos(J, k), bits in 0:(2^k-1)
        u = zeros(1 + 2J)
        u[1] = 1
        for (t, j) in enumerate(S)
            u[1+(((bits >> (t - 1)) & 1) == 1 ? j : J + j)] = 1
        end
        push!(out, u)
    end
    return out
end

function nv_uset(d)
    J = length(d.r)
    n1_ = 1 + 2J
    G = Vector{Vector{Float64}}()
    for j in 1:J
        g = zeros(n1_); g[1] = -1; g[1+j] = 1; g[1+J+j] = 1; push!(G, g)        # zeta+_j + zeta-_j <= 1
    end
    g = zeros(n1_); g[1] = -d.Gamma; g[2:end] .= 1; push!(G, g); push!(G, -g)   # budget
    verts = budget_vertices(J, Int(d.Gamma))
    xi(j) = (v = zeros(n1_); v[1] = d.xibar[j];                                 # xi_j as a linear form in u
             for kk in (j, mod1(j + 1, J)); v[1+kk] += d.xihat[j]; v[1+J+kk] -= d.xihat[j]; end; v)
    return reduce(vcat, [g' for g in G]), verts, xi
end

function newsvendor_xb(J::Int)                      # case 0
    d = nv_data(J)
    n1_ = 1 + 2J
    Gt, verts, xi = nv_uset(d)
    rows = Row[]
    for j in 1:J
        B = zeros(1, J)
        B[1, j] = -1.0
        Aa = zeros(1, n1_); Aa[1, 1] = -d.s[j]
        push!(rows, Row(reshape(-(d.r[j] - d.s[j]) .* xi(j), 1, n1_), [(j, Aa)], B))
        Ab = zeros(1, n1_); Ab[1, 1] = -(d.r[j] + d.p[j])
        push!(rows, Row(reshape(d.p[j] .* xi(j), 1, n1_), [(j, Ab)], B))
    end
    meta = Dict{Symbol,Any}(:rball => 1e3)
    xmax = 2 * maximum(d.xibar .+ 2 .* d.xihat)
    # right-hand-side uncertainty: the inner value is convex in u, so the vertices of U are exact
    return Inst("newsvendor J=$J case 0", copy(d.c), zeros(J), fill(float(xmax), J), zeros(0, J), Float64[], Gt,
        zeros(0, 0), zeros(0, n1_ - 1), Float64[], ones(1, J), rows, verts, 10.0, meta)
end

function newsvendor(J::Int, case::String)
    case == "0" && return newsvendor_xb(J)
    d = nv_data(J)
    theta, delta = switches(case, NV_SWITCH.theta_on, NV_SWITCH.delta_on)
    n1_, n3_, n2_ = 1 + 2J, 1 + 2J, 4J
    ip(j) = 1 + j
    im(j) = 1 + J + j
    iv(j) = 1 + j
    iw(j) = 1 + J + j
    iq(j) = j
    io(j) = J + j
    ib(j) = 2J + j
    ifx(j) = 3J + j
    Gt, verts, xi = nv_uset(d)
    # V(u): Hv vbar + Hu ubar <= h
    Hv, Hu, h = Vector{Vector{Float64}}(), Vector{Vector{Float64}}(), Float64[]
    addv!(hv, hu, hh) = (push!(Hv, hv); push!(Hu, hu); push!(h, hh))
    for j in 1:J
        hv = zeros(n3_ - 1); hv[iv(j)-1] = 1
        hu = zeros(n1_ - 1); hu[ip(j)-1] = -theta
        addv!(hv, hu, 1 - theta)
        hv = zeros(n3_ - 1); hv[iw(j)-1] = 1
        hu = zeros(n1_ - 1); hu[im(j)-1] = -theta
        addv!(hv, hu, 1 - theta)
    end
    addv!(ones(n3_ - 1), zeros(n1_ - 1), d.GammaV)
    D = zeros(n3_, n2_)
    for j in 1:J
        D[1, iq(j)] = -d.r[j]
        D[1, io(j)] = -d.s[j]
        D[iw(j), io(j)] = d.shat[j]
        D[1, ib(j)] = d.p[j]
        D[iv(j), ib(j)] = d.phat[j]
        D[1, ifx(j)] = d.e[j]
    end
    urow(v) = (C = zeros(n3_, n1_); C[1, :] = v; C)
    noA = Tuple{Int,Matrix{Float64}}[]
    rows = Row[]
    for j in 1:J                                    # q_j <= xi_j(u)
        B = zeros(n3_, n2_); B[1, iq(j)] = 1
        push!(rows, Row(urow(-xi(j)), noA, B))
    end
    for j in 1:J                                    # q_j + o_j <= x_j + (1 - delta zeta+_j) f_j
        B = zeros(n3_, n2_); B[1, iq(j)] = 1; B[1, io(j)] = 1; B[1, ifx(j)] = -1
        A = zeros(n3_, n1_); A[1, 1] = -1
        P = zeros(n1_, n2_); P[ip(j), ifx(j)] = delta
        push!(rows, Row(zeros(n3_, n1_), [(j, A)], B, P))
    end
    for j in 1:J                                    # xi_j(u) - q_j <= b_j
        B = zeros(n3_, n2_); B[1, iq(j)] = -1; B[1, ib(j)] = -1
        push!(rows, Row(urow(xi(j)), noA, B))
    end
    append!(rows, sign_rows(n1_, n3_, n2_))
    # solved in the money unit 100 (relax.jl): without it the large weights make MOSEK leave many solves uncertified
    meta = Dict{Symbol,Any}(:rball => 1e6, :unit => 100.0, :rball_unit => 1e2, :Ustart => verts)
    # multipliers of the inner dual: at most r_j + p_j + phat_j (sales, unmet demand) and e_j / (1 - delta) (stock)
    ab = 2 * max(maximum(d.r .+ d.p .+ d.phat), maximum(d.e) / (1 - delta))
    xmax = 2 * maximum(d.xibar .+ 2 .* d.xihat)
    # V independent of u and fixed recourse: the inner value is convex in u, so the vertices of U are exact
    return Inst("newsvendor J=$J case $(case)", copy(d.c), zeros(J), fill(float(xmax), J),
        zeros(0, J), Float64[], Gt, reduce(vcat, [r' for r in Hv]), reduce(vcat, [r' for r in Hu]), h, D, rows,
        case == "I" ? verts : nothing, ab, meta)
end

# =============================================================================
#  Temporal network. Case 0: the example of Xu and Burer (2018), Section 5.1, with the 1-norm set,
#     min_y max_{xi in Xi_1} y_s,  y_k >= xi_k + y_{k-1},  y_k >= 1 - xi_k + y_{k-1},  Xi_1 = {||xi - 1/2||_1 <= 1/2},
#  with u = (1, xi) and U given by its 2^s facets. Values: exact (s+1)/2, affine s.
#  Cases I and IV: crashing at uncertain prices. First stage: crash capacity x_k in [0, fbar] at the unit price cx. After
#  the durations are known the planner fixes the event times y_k and may crash stage k further by f_k in [0, fbar],
#  then the tardiness rate 1 + phat v_0 and the crash prices e + ehat w_k are revealed,
#     y_k >= xi_k + y_{k-1} - (1 - delta xi_k)(x_k + f_k),  y_k >= 1 - xi_k + y_{k-1} - (1 - delta xi_k)(x_k + f_k),
#     V(u) = {v_0, w >= 0 : v_0 <= 1,  w_k <= 1 - theta + theta xi_k,  v_0 + sum_k w_k <= GammaV},
#  with y = (y_1..y_s, f_1..f_s) and v = (1, v_0, w).
# =============================================================================
const TN = (e=1.25, ehat=0.5, phat=1.0, fbar=0.5, GammaV=2.0, theta_on=0.5, delta_on=0.2, cx=1.1)

function tn_uset(s::Int)
    G = Vector{Vector{Float64}}()
    for bits in 0:(2^s-1)                           # facets sum_i sigma_i (xi_i - 1/2) <= 1/2
        sg = [((bits >> (i - 1)) & 1) == 1 ? 1.0 : -1.0 for i in 1:s]
        push!(G, vcat(-(sum(sg) + 1) / 2, sg))
    end
    verts = Vector{Vector{Float64}}()               # vertices 1/2 +- 1/2 e_i
    for i in 1:s, sgn in (1.0, -1.0)
        xi = fill(0.5, s)
        xi[i] += 0.5sgn
        push!(verts, vcat(1.0, xi))
    end
    return reduce(vcat, [g' for g in G]), verts
end

function temporal_xb(s::Int)                        # case 0, no first-stage decision: one dummy x fixed at 0
    n1_ = s + 1
    Gt, verts = tn_uset(s)
    D = zeros(1, s)
    D[1, s] = 1.0
    rows = Row[]
    for k in 1:s, side in (:a, :b)                  # a: xi_k + y_{k-1} - y_k <= 0,  b: 1 - xi_k + y_{k-1} - y_k <= 0
        C = zeros(1, n1_)
        side == :a ? (C[1, 1+k] = 1.0) : (C[1, 1] = 1.0; C[1, 1+k] = -1.0)
        B = zeros(1, s)
        B[1, k] = -1.0
        k >= 2 && (B[1, k-1] = 1.0)
        push!(rows, Row(C, Tuple{Int,Matrix{Float64}}[], B))
    end
    meta = Dict{Symbol,Any}(:rball => 1e3)
    return Inst("temporal network s=$s case 0", [0.0], [0.0], [0.0], zeros(0, 1), Float64[], Gt,
        zeros(0, 0), zeros(0, s), Float64[], D, rows, verts, 10.0, meta)
end

function temporal(s::Int, case::String)
    case == "0" && return temporal_xb(s)
    d = TN
    theta, delta = switches(case, d.theta_on, d.delta_on)
    Gt, verts = tn_uset(s)
    n1_, n2_, n3_ = s + 1, 2s, s + 2
    iy(k) = k
    ifx(k) = s + k
    Hv, Hu, h = Vector{Vector{Float64}}(), Vector{Vector{Float64}}(), Float64[]
    addv!(hv, hu, hh) = (push!(Hv, hv); push!(Hu, hu); push!(h, hh))
    hv = zeros(n3_ - 1); hv[1] = 1; addv!(hv, zeros(n1_ - 1), 1.0)                      # v_0 <= 1
    for k in 1:s                                                                       # w_k <= 1 - theta + theta xi_k
        hv = zeros(n3_ - 1); hv[1+k] = 1
        hu = zeros(n1_ - 1); hu[k] = -theta
        addv!(hv, hu, 1 - theta)
    end
    addv!(ones(n3_ - 1), zeros(n1_ - 1), d.GammaV)                                      # budget
    D = zeros(n3_, n2_)
    D[1, iy(s)] = 1.0
    D[2, iy(s)] = d.phat
    for k in 1:s
        D[1, ifx(k)] = d.e
        D[2+k, ifx(k)] = d.ehat
    end
    noA = Tuple{Int,Matrix{Float64}}[]
    rows = Row[]
    for k in 1:s
        for side in (:a, :b)                        # a: xi_k + y_{k-1} - y_k - (1 - delta xi_k)(x_k + f_k) <= 0, b: with 1 - xi_k
            C = zeros(n3_, n1_)
            side == :a ? (C[1, 1+k] = 1.0) : (C[1, 1] = 1.0; C[1, 1+k] = -1.0)
            B = zeros(n3_, n2_)
            B[1, iy(k)] = -1.0
            k >= 2 && (B[1, iy(k-1)] = 1.0)
            B[1, ifx(k)] = -1.0
            P = zeros(n1_, n2_); P[1+k, ifx(k)] = delta
            A = zeros(n3_, n1_); A[1, 1] = -1.0; A[1, 1+k] = delta
            push!(rows, Row(C, [(k, A)], B, P))
        end
        C = zeros(n3_, n1_); C[1, 1] = -d.fbar     # f_k <= fbar
        B = zeros(n3_, n2_); B[1, ifx(k)] = 1.0
        push!(rows, Row(C, noA, B))
    end
    append!(rows, sign_rows(n1_, n3_, n2_))
    meta = Dict{Symbol,Any}(:rball => 1e3, :Ustart => verts)
    # V independent of u and fixed recourse: the inner value is convex in u, so the vertices of U are exact
    return Inst("temporal network s=$s case $(case)", fill(d.cx, s), zeros(s), fill(d.fbar, s),
        zeros(0, s), Float64[], Gt, reduce(vcat, [r' for r in Hv]), reduce(vcat, [r' for r in Hu]), h, D, rows,
        case == "I" ? verts : nothing, 10.0, meta)
end

# =============================================================================
#  The instances and their two-stage models
# =============================================================================
function instance(problem::String, size, case::String)
    case in CASES || error("unknown case $case")
    problem == "valentine" && return valentine(size, case)
    problem == "newsvendor" && return newsvendor(size, case)
    problem == "temporal" && return temporal(size, case)
    error("unknown problem $problem")
end

# The two-stage ARO model of an instance (cases I and IV) and the map from its decision to a decision x of the instance.
# Without second-stage uncertainty express orders (newsvendor) and crashing (temporal network) never pay, also where they
# lose efficiency (delta > 0), so the recourse is eliminated and the model is the case 0 problem, one linear program over
# the vertices of U. The case 0 problem of the temporal network has no first-stage decision: x = 0.
# For Valentine the recourse of the nominal model depends on u in case IV, it has no such reduction.
function twostage_model(problem::String, size, case::String)
    problem == "valentine" && return valentine(size, case; nominal=true), identity
    problem == "newsvendor" && return newsvendor(size, "0"), identity
    return temporal(size, "0"), x -> zeros(size)
end
