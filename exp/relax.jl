# =============================================================================
#  relax.jl  --  the one builder of every conic program of the experiments.
#
#     relax(I; hub, r, rows, aff)
#
#  is the hub relaxation of the paper on the level of doubly nonnegative matrices, with the minimum over x folded in
#  by LP duality (the decision comes back as a dual):
#     hub    the branches in the hub (1 = objective, i + 1 = constraint i). Empty: the sparse relaxation (SPARSE).
#            All branches: the dense lift (CP). In between: the levels of the hierarchy.
#     r      radius of the trace bound (T_p), nothing = no trace bound
#     rows   data of the rows of the refined formulation, nothing = none (see refined_rows!)
#     aff    true = the affine policy (AARC-COP) on the level of doubly nonnegative matrices instead (see relax_once).
#            Its layout is layout(I; aff=true)
#
#  Formulation (the same at every level). The programs are in the reduced coordinates of the paper (section "The
#  programs in reduced coordinates"): the lifted vector is psi = (u, alpha_0, .., alpha_m, f_1, .., f_m), the vector xi
#  of the paper with alpha_j = v_j, but without the coordinates that do not occur,
#     - an objective or a row without vbar has vhat_j alone,
#     - f_j has only the columns of u with a nonzero row in P_j, and the objective has no f_0,
#     - coordinates of u that do not enter the problem are dropped (drop_dead_u in problems.jl),
#  plus one slack per linear row of U and of V. The slacks of the U- and V-rows are linear functions of the other
#  coordinates and are eliminated: a block is a PSD matrix on its base coordinates only, and every product of two
#  nonnegative linear forms of a block (coordinates and slacks) is a linear inequality.
#     branches    branch j = (vhat_j, vbar_j, f_j), j = 0 the objective, j = 1..m the constraints, the sign constraints
#                 of the recourse among them. f_j is present where row j has a u-dependent recourse (case IV)
#     blocks      hub + one branch outside the hub each: m + 1 blocks at level 0, m + 1 - p with p branches in the hub
#     kernel rows normalisation (P), multiplied by every coordinate that has both entries, and coupling (C_p),
#                 multiplied by the coordinates of the hub (by all coordinates once every branch is in the hub)
#     bilinear rows of V(u) that contain u (case IV), cone rows of f_j (case IV)
#  The trace bound (T_p), the auxiliary ball and the rows of the refined formulation refer to the reduced vector, with
#  the radius of the reduced vector (radius_of in chain.jl).
#  A value counts only if MOSEK reports OPTIMAL and the auxiliary ball does not change it.
#  Needs model.jl.
# =============================================================================

# ----- layout of the lifted vector
struct Layout
    N::Int
    u::Vector{Int}
    br::Vector{NamedTuple}                       # per branch: kind, a = (vhat_j, vbar_j), s (slacks), srows, f, fc
    base::Vector{Int}                            # coordinates that are not eliminated: u, vhat_j, vbar_j, f_j
    supp::Vector{Vector{Tuple{Int,Float64}}}     # coordinate -> linear combination of base coordinates
    eqrows::Vector{Vector{Float64}}              # rows without an eliminated slack: normalisation, coupling
    cpl::Vector{Bool}                            # eqrows[t] is a coupling row
    brbase::Vector{Vector{Int}}                  # base coordinates of branch j
    aff::Bool                                    # layout of (AARC-COP), see layout
end
branches(L::Layout) = collect(eachindex(L.br))

# aff = true: the coordinates of (AARC-COP). The normalisation of the objective block is the single row
# Xi_0[uhat, vhat_0] = 1, so vhat_0 is a coordinate like the other vhat_j and not equal to uhat: there is no row
# vhat_0 = uhat, and the rows of V(u) of the objective branch are those of a constraint branch.
# kind: :obj the objective branch with vhat_0 = uhat, :vec a branch with vbar_j, :scal a branch with vhat_j alone.
function layout(I::Inst; aff::Bool=false)
    pos = 0
    nxt(k) = (r = (pos+1):(pos+k); pos += k; collect(r))
    m1, nn3 = n1(I), n3(I)
    u = nxt(m1)
    su = nxt(size(I.Gt, 1))
    br = Vector{NamedTuple}()
    s0 = objfree(I)
    a = nxt(s0 ? 1 : nn3)
    sr = s0 ? Int[] : aff ? linrows(I) : collect(1:nq(I))
    push!(br, (kind=!aff ? :obj : s0 ? :scal : :vec, a=a, s=nxt(length(sr)), srows=sr, f=Int[], fc=Int[]))
    for r in I.rows                              # f_j = vhat_j ubar, only the u-columns fc of P_j
        fc, s1 = Pcols(r), vfree(r)
        a = nxt(s1 ? 1 : nn3)
        sr = s1 ? Int[] : linrows(I)
        push!(br, (kind=s1 ? :scal : :vec, a=a, s=nxt(length(sr)), srows=sr, f=nxt(length(fc)), fc=fc))
    end
    N = pos
    # homogeneous rows g'psi = 0
    R = Vector{Vector{Float64}}()
    for r in 1:size(I.Gt, 1)                     # Gt u + s_u = 0
        g = zeros(N); g[u] = I.Gt[r, :]; g[su[r]] = 1; push!(R, g)
    end
    for b in br
        if b.kind == :obj
            for (k, q) in enumerate(b.srows)     # Hv vbar_0 + Hu ubar - h uhat + s = 0  (vhat_0 = uhat)
                g = zeros(N)
                g[b.a[2:end]] = I.Hv[q, :]
                g[u[2:end]] .+= I.Hu[q, :]
                g[u[1]] -= I.h[q]
                g[b.s[k]] = 1
                push!(R, g)
            end
            g = zeros(N); g[b.a[1]] = 1; g[u[1]] = -1; push!(R, g)           # vhat_0 = uhat
        elseif b.kind == :vec
            for (k, q) in enumerate(b.srows)     # Hv vbar_j - h vhat_j + s = 0
                g = zeros(N)
                g[b.a[2:end]] = I.Hv[q, :]
                g[b.a[1]] -= I.h[q]
                g[b.s[k]] = 1
                push!(R, g)
            end
        end
    end
    for k in 1:n2(I)                             # coupling  D'v_0 + sum_i B_i' v_i + P-terms = 0
        g = zeros(N)
        g[br[1].a] .+= I.D[eachindex(br[1].a), k]
        for (i, r) in enumerate(I.rows)
            b = br[i+1]
            b.kind == :scal ? (g[b.a[1]] += r.B[1, k]) : (g[b.a] .+= r.B[:, k])
            for (t, c) in enumerate(b.fc)
                g[b.f[t]] += r.P[c, k]
            end
        end
        push!(R, g)
    end
    slack = Set(vcat(su, [b.s for b in br]...))
    supp = [[(i, 1.0)] for i in 1:N]
    eqrows = Vector{Vector{Float64}}()
    for g in R
        ss = [i for i in findall(!iszero, g) if i in slack]
        if isempty(ss)
            push!(eqrows, g)
        else
            length(ss) == 1 || error("row with several slacks")
            s = ss[1]
            supp[s] = [(i, -g[i] / g[s]) for i in findall(!iszero, g) if i != s]
            all(!(i in slack) for (i, _) in supp[s]) || error("slack defined through another slack")
        end
    end
    cpl = [t > length(eqrows) - n2(I) for t in eachindex(eqrows)]             # the coupling rows are the last n_y rows
    return Layout(N, u, br, [i for i in 1:N if !(i in slack)], supp, eqrows, cpl, [vcat(b.a, b.f) for b in br], aff)
end

# ----- bounds lo_c <= u_c <= hi_c of the coordinates of u over U (cached per set U)
const U_BOX = Dict{UInt64,Tuple{Vector{Float64},Vector{Float64}}}()
function u_box(I::Inst)
    get!(U_BOX, hash(I.Gt)) do
        m1 = n1(I)
        lo, hi = fill(-Inf, m1), fill(Inf, m1)
        for c in 2:m1, sense in (MOI.MIN_SENSE, MOI.MAX_SENSE)
            md = Model(lp_opt())
            @variable(md, u[1:m1] >= 0)
            @constraint(md, u[1] == 1)
            @constraint(md, I.Gt * u .<= 0)
            @objective(md, sense, u[c])
            optimize!(md)
            termination_status(md) == MOI.OPTIMAL || continue
            sense == MOI.MIN_SENSE ? (lo[c] = objective_value(md)) : (hi[c] = objective_value(md))
        end
        (lo, hi)
    end
end

# ----- rows of V(u) that contain u, for the vector branches j >= 1 and in (AARC-COP) also for the objective, lifted:
#   Hv Psi[vbar_j, uhat] - h Psi[vhat_j, uhat] + Hu Psi[ubar, vhat_j] <= 0
function bilinear_rows!(md, X, I::Inst, L::Layout)
    for b in L.br
        b.kind == :vec || continue
        for q in 1:nq(I)
            q in b.srows && continue
            u1 = L.u[1]
            @constraint(md, sum(I.Hv[q, k] * X(b.a[k+1], u1) for k in 1:n3(I)-1) - I.h[q] * X(b.a[1], u1) +
                            sum(I.Hu[q, k] * X(L.u[k+1], b.a[1]) for k in 1:n1(I)-1) <= 0)
        end
    end
end

# ----- cone rows of case IV. uhat f_{i,c} = vhat_i ubar_c lifted: Psi[f_{i,c}, uhat] = Psi[vhat_i, u_c].
# The bounds of ubar_c over U carry over to f: phi = f_{i,c} - lo_c vhat_i >= 0 and phi = hi_c vhat_i - f_{i,c} >= 0 on
# the block cone, and every product of such a phi with a nonnegative linear form of its block is a row: with every
# coordinate, with the slacks of the U rows, with the slacks of the V rows of the branches in the block and with every
# other phi of the branch. blockof(j): the coordinates of the block of branch j.
function f_rows!(md, X, I::Inst, L::Layout, blockof)
    any(b -> !isempty(b.fc), L.br) || return
    lo, hi = u_box(I)
    lin(g, h) = sum(gv * hv * X(a, c) for (a, gv) in g for (c, hv) in h; init=AffExpr(0.0))
    for (j, b) in enumerate(L.br)
        isempty(b.fc) && continue
        for (t, c) in enumerate(b.fc)
            @constraint(md, X(b.f[t], L.u[1]) == X(b.a[1], L.u[c]))
        end
        phis = Vector{Vector{Tuple{Int,Float64}}}()
        for (t, c) in enumerate(b.fc)
            isfinite(lo[c]) && push!(phis, [(b.f[t], 1.0), (b.a[1], -lo[c])])
            isfinite(hi[c]) && push!(phis, [(b.a[1], hi[c]), (b.f[t], -1.0)])
        end
        K = blockof(j)
        Ks = Set(K)
        others = [[(k, 1.0)] for k in K]                                       # coordinates of the block
        for r in 1:size(I.Gt, 1)                                               # U rows: -Gt u >= 0
            push!(others, [(L.u[k], -I.Gt[r, k]) for k in 1:n1(I) if I.Gt[r, k] != 0])
        end
        for b2 in L.br                                                         # V rows without u of the branches in the block
            (b2.kind in (:vec, :obj) && all(in(Ks), b2.a)) || continue
            for q in b2.srows
                b2.kind == :obj && any(!iszero, I.Hu[q, :]) && continue
                g = [(b2.a[k+1], -I.Hv[q, k]) for k in 1:n3(I)-1 if I.Hv[q, k] != 0]
                push!(g, b2.kind == :vec ? (b2.a[1], I.h[q]) : (L.u[1], I.h[q]))
                push!(others, g)
            end
        end
        for (s, g) in enumerate(phis)
            for h in others
                @constraint(md, lin(g, h) >= 0)
            end
            for h in phis[s:end]
                @constraint(md, lin(g, h) >= 0)
            end
        end
    end
end

# ----- rows of the refined formulation. rows = (cU, RU2c, hwU, cV, RV2c, Lami, Lam), see bounds in chain.jl:
#   (T_u), (T_v), (T_f)  bodies inside the balls around the centres cU, cV (midpoints of the coordinatewise bounds, see
#                        body_boxes in chain.jl), with the squared radii RU2c, RV2c and, for f, those of its columns.
#                        A part that the reduced vector does not have has no row
#   (Lambda)             Xi_i (Lambda_i e_uhat - e_vhat_i) >= 0 on the coordinates of block i, where Lami[i] is finite
#   (Lambda_Sigma)       sum_i E_u Xi_i e_vhat_i <= Lambda E_u Xi_0 e_uhat, if Lam is finite
# unit: X is in the scaled coordinates of relax_once, in which the weights of the rows are vhat_i / unit. The rows of the
# bodies are homogeneous and stay the same.
function refined_rows!(md, X, I::Inst, L::Layout, rows, unit)
    u1 = L.u[1]
    ub = L.u[2:end]
    @constraint(md, sum(X(c, c) for c in ub) - 2 * sum(rows.cU[k] * X(ub[k], u1) for k in eachindex(ub)) +
                    dot(rows.cU, rows.cU) * X(u1, u1) <= rows.RU2c * X(u1, u1))
    for (j, b) in enumerate(L.br)
        a1 = b.a[1]
        if length(b.a) > 1
            vb = b.a[2:end]
            @constraint(md, sum(X(c, c) for c in vb) - 2 * sum(rows.cV[k] * X(vb[k], a1) for k in eachindex(vb)) +
                            dot(rows.cV, rows.cV) * X(a1, a1) <= rows.RV2c * X(a1, a1))
        end
        if !isempty(b.f)
            cc = [rows.cU[c-1] for c in b.fc]
            rr = sum(rows.hwU[c-1]^2 for c in b.fc)
            @constraint(md, sum(X(c, c) for c in b.f) - 2 * sum(cc[t] * X(b.f[t], a1) for t in eachindex(cc)) +
                            dot(cc, cc) * X(a1, a1) <= rr * X(a1, a1))
        end
        if j >= 2 && isfinite(rows.Lami[j-1])
            for c in vcat(L.u, L.brbase[j])
                @constraint(md, X(c, a1) <= rows.Lami[j-1] / unit * X(c, u1))
            end
        end
    end
    if isfinite(rows.Lam)
        for c in L.u
            @constraint(md, sum(X(c, L.br[i+1].a[1]) for i in eachindex(I.rows)) <= rows.Lam / unit * X(c, u1))
        end
    end
end

# ----- sum_i <M_i(x), Psi[v_i, u]> + c'x with the minimum over x folded in by LP duality. Returns the constraints
# whose duals are x. unit: X is in the scaled coordinates of relax_once, and the objective is the value divided by unit.
# The rows and piv, zlo, zhi are divided by unit as well, so the duals are x itself.
function objective_min_x!(md, X, I::Inst, L::Layout, unit)
    mom(i, M) = begin                                  # <M, Psi[v_i, u]>
        b = L.br[i+1]
        if b.kind == :scal
            sum(M[1, c] * X(b.a[1], L.u[c]) for c in 1:n1(I) if M[1, c] != 0; init=0.0)
        else
            sum(M[a, c] * X(b.a[a], L.u[c]) for a in 1:n3(I), c in 1:n1(I) if M[a, c] != 0; init=0.0)
        end
    end
    constpart = sum(mom(i, r.C) for (i, r) in enumerate(I.rows))
    g = [I.c[l] / unit + sum((mom(i, A) for (i, r) in enumerate(I.rows) for (ll, A) in r.A if ll == l); init=0.0) for l in 1:nx(I)]
    np = size(I.Ax, 1)
    @variable(md, piv[1:np] >= 0)
    @variable(md, zlo[1:nx(I)] >= 0)
    @variable(md, zhi[1:nx(I)] >= 0)
    con = @constraint(md, [l = 1:nx(I)], (np > 0 ? sum(I.Ax[k, l] * piv[k] for k in 1:np) : 0.0) + zlo[l] - zhi[l] - g[l] == 0)
    @objective(md, Max, constpart + (np > 0 ? dot(I.bx, piv) : 0.0) + dot(I.xlo, zlo) - dot(I.xhi, zhi))
    return con
end

# ----- one conic program with the auxiliary ball of radius rball.
# aff = true: the doubly nonnegative counterpart of the conic dual of (AARC-COP) instead,
#     max sum_j Theta_j . Xi_j   s.t.  sum_j Gamma_j Xi_j E_u' = O,  Xi_0[uhat, vhat_0] = 1,  Xi_j in DNN(E^j) for all j.
# Compared with the sparse relaxation the blocks do not share their u-part (every block has its own copy of the entries
# of two coordinates of u), and the objective block has only this one normalisation, neither Xi_0 pi = 0 nor
# Xi_0[uhat, uhat] = 1: in the dual S_j = O and psi = tau e_uhat, see the section on the relation between (AARC-COP) and
# (SPARSE-COP). Its value is therefore at least the sparse value, and at least the value of the affine policy (the dual
# cone of these matrices lies inside COP(E^j)).
# unit: the money unit of the solve. The weights vhat_i of the constraints, and with them vbar_i and f_i, are amounts of
# money per unit of a constraint, so their size depends on the currency. MOSEK gets the lifted matrix in the coordinates
#     xi~ = xi / sig,  sig = 1 for u and the objective branch, sig = unit for the constraint branches,
# i.e. X[i, j] = sig_i sig_j X~[i, j], every row divided by its common factor and the objective divided by unit. This is
# the same program: (T_p) and the rows of the refined formulation are imposed in the original coordinates, with r and the
# Lambda_i as they are. Only the auxiliary ball, sum of X~[c, c] <= rball, is a ball in the scaled coordinates. The value
# and x come back in the units of the instance.
# solve = false: the model is built and not solved, the result is the model and its blocks (size_table.jl).
function relax_once(I::Inst, L::Layout; hub::Vector{Int}=Int[], r=nothing, rows=nothing, rball=I.meta[:rball],
    aff::Bool=false, solve::Bool=true, unit::Float64=1.0)
    N = L.N
    L.aff == aff || error("layout(I; aff=$(L.aff)) used with aff = $aff")
    sig = unit_scale(L, unit)
    aff && !(isempty(hub) && r === nothing && rows === nothing) && error("aff: no hub, no trace bound, no rows")
    hubc = vcat(L.u, [L.brbase[j] for j in hub]...)
    blocks = [vcat(hubc, L.brbase[k]) for k in branches(L) if !(k in hub)]          # aff: block 1 = objective
    isempty(blocks) && push!(blocks, hubc)
    uset = Set(L.u)
    tag(a, b, k) = (aff && a in uset && b in uset) ? k : 0   # aff: the u-part of block k is its own
    Xk = Set{Tuple{Int,Int,Int}}()               # specified entries (i, j, tag)
    for (k, B) in enumerate(blocks), a in B, b in B
        a <= b && push!(Xk, (a, b, tag(a, b, k)))
    end
    # all pairs of the coordinates (with eliminated slacks) inside a block: the entrywise inequalities
    pairs = Tuple{Int,Int,Int}[]                 # (i, j, block)
    seen = Set{Tuple{Int,Int,Int}}()
    for (kb, B) in enumerate(blocks)
        Bs = Set(B)
        coords = [i for i in 1:N if all(a in Bs for (a, _) in L.supp[i])]
        for (p, i) in enumerate(coords), j in coords[p:end]
            k = (minmax(i, j)..., aff ? kb : 0)  # aff: the pairs of the u-part once per block
            k in seen && continue
            push!(seen, k)
            push!(pairs, (k[1], k[2], kb))
        end
    end
    # kernel rows times columns with all the entries: (S, g_S, c, blocks of the entries). The normalisation (P_p) is
    # multiplied by every such column. The coupling (C_p) is multiplied by the columns of the hub, which is u alone at
    # level 0 and with aff, and every coordinate once all branches are in the hub (the dense lift).
    kern = Tuple{Vector{Int},Vector{Float64},Int,Vector{Int}}[]
    hubcols = Set(length(hub) == length(L.br) ? L.base : hubc)
    # The coupling reads the constraint branches (weights in the unit) and the objective branch: D is divided by unit.
    coef(t, g, S) = L.cpl[t] ? g[S] .* sig[S] ./ unit : g[S]
    if aff
        # only the coupling, multiplied by u. Every coordinate of a branch lies in one block, that of its entry with u
        owner(a) = findfirst(B -> a in B, blocks)
        for (t, g) in enumerate(L.eqrows)
            S = findall(!iszero, g)
            for c in L.u
                push!(kern, (S, coef(t, g, S), c, owner.(S)))
            end
        end
    else
        for (t, g) in enumerate(L.eqrows)
            S = findall(!iszero, g)
            for c in L.base
                L.cpl[t] && !(c in hubcols) && continue
                all((minmax(a, c)..., 0) in Xk for a in S) && push!(kern, (S, coef(t, g, S), c, zeros(Int, length(S))))
            end
        end
    end
    md = Model(sdp_opt())
    Xd = Dict{Tuple{Int,Int,Int},VariableRef}(k => @variable(md) for k in Xk)
    Xb(i, j, k) = Xd[(minmax(i, j)..., tag(i, j, k))]     # entry of block k
    X(i, j) = Xb(i, j, 0)                        # fails on an entry outside the blocks, and with aff on the u-part
    isbase(i) = length(L.supp[i]) == 1 && L.supp[i][1] == (i, 1.0)
    entb(i, j, k) = sum(ci * cj * Xb(a, b, k) for (a, ci) in L.supp[i], (b, cj) in L.supp[j]; init=AffExpr(0.0))
    for (k, B) in enumerate(blocks)
        @constraint(md, Symmetric([Xb(a, b, k) for a in B, b in B]) in PSDCone())
    end
    for (i, j, k) in pairs
        if isbase(i) && isbase(j)
            set_lower_bound(Xb(i, j, k), 0.0)
        else
            @constraint(md, entb(i, j, k) >= 0)
        end
    end
    for (S, gs, c, ks) in kern
        @constraint(md, sum(gs[t] * Xb(a, c, ks[t]) for (t, a) in enumerate(S)) == 0)
    end
    bilinear_rows!(md, X, I, L)
    # the cone rows of a hub branch use every coordinate, those of a branch outside the hub its own block
    f_rows!(md, X, I, L, j -> j in hub ? vcat(L.u, L.brbase...) : vcat(hubc, L.brbase[j]))
    u1 = L.u[1]
    @constraint(md, Xb(u1, aff ? L.br[1].a[1] : u1, 1) == 1)
    # the auxiliary ball: the trace of the reduced vector, with aff the u-part once per block
    trace = aff ? sum(sum(Xb(i, i, k) for i in B) for (k, B) in enumerate(blocks)) : sum(X(i, i) for i in L.base)
    @constraint(md, trace <= rball)
    # (T_p) in the original coordinates is sum of sig_c^2 X~[c, c] <= r, divided by unit^2. The ball implies it if
    # r >= rball max(sig)^2, and it is then left out (with such rows MOSEK reported OPTIMAL for wrong values).
    timplied = r !== nothing && r >= rball * maximum(sig)^2
    if r !== nothing && !timplied
        for B in blocks
            @constraint(md, sum((sig[c] / unit)^2 * X(c, c) for c in B) <= r / unit^2)
        end
    end
    rows === nothing || refined_rows!(md, X, I, L, rows, unit)
    con = objective_min_x!(md, X, I, L, unit)
    solve || return (md=md, blocks=blocks)
    optimize!(md)
    out = (status=string(termination_status(md)), x=nothing, timplied=timplied)
    (has_values(md) && has_duals(md)) || return merge(out, (val=NaN, ball=false))
    return merge(out, (x=clamp.(abs.(dual.(con)), I.xlo, I.xhi), val=unit * objective_value(md), ball=value(trace) > 0.99rball))
end

# the factors sig of the coordinates in relax_once (slacks have the factor of their branch, those of U have 1)
function unit_scale(L::Layout, unit)
    sig = ones(L.N)
    for b in L.br[2:end]
        sig[vcat(b.a, b.s, b.f)] .= unit
    end
    return sig
end

# ----- the certified value. The auxiliary ball must not change the value. A solve is accepted if MOSEK reports OPTIMAL
# and (a) the ball is inactive, or (b) another OPTIMAL solve at a different radius has the same value: the value is a
# concave nondecreasing function of the radius, so two equal values mean that it is constant from the smaller radius
# on. If the first solve is not accepted, other radii are tried (never above 1e8, where MOSEK reported OPTIMAL for
# points that violate the constraints). The status of MOSEK and the point it returns on an unbounded optimal face can
# change from run to run, and with them which solves are accepted.
const BALL_F = (1.0, 10.0, 100.0, 0.01, 1e4)       # the radii tried, in this order: f * rball
start_ball(I::Inst, unit) = unit == 1.0 ? I.meta[:rball] : I.meta[:rball_unit]
function relax(I::Inst; hub::Vector{Int}=Int[], r=nothing, rows=nothing, aff::Bool=false, L::Layout=layout(I; aff=aff))
    unit = get(I.meta, :unit, 1.0)
    rball = start_ball(I, unit)
    first, tried = nothing, String[]
    opt = Any[]                                    # the OPTIMAL solves with an active ball: (radius, result)
    for f in BALL_F
        (f == 1.0 || (f * rball <= 1e8 && remaining() > 2.0)) || continue
        h = relax_once(I, L; hub=hub, r=r, rows=rows, rball=f * rball, aff=aff, unit=unit)
        f == 1.0 && (first = h)
        push!(tried, @sprintf("radius %.0e: %s%s", f * rball, h.status,
            h.status == "OPTIMAL" ? @sprintf(" %.8g%s", h.val, h.ball ? " (ball active)" : "") : ""))
        h.status == "OPTIMAL" || continue
        timp = h.timplied ? ", trace bound implied by the ball and left out" : ""
        h.ball || return merge(h, (info=@sprintf("ball radius %.0e", f * rball) * timp,))
        k = findfirst(s -> abs(s[2].val - h.val) <= 1e-6 * max(1.0, abs(h.val)), opt)
        if k !== nothing
            a, b = minmax(opt[k][1], f * rball)
            return merge(opt[k][2], (info=@sprintf("ball active, same value at the radii %.0e and %.0e", a, b) * timp,))
        end
        push!(opt, (f * rball, h))
    end
    # not certified: the result of the first solve, with what every radius gave
    return merge(first, (status=(first.status == "OPTIMAL" ? "UNCERTIFIED(BALL_ACTIVE)" : "UNCERTIFIED(" * first.status * ")"),
        info=join(tried, "; ")))
end
