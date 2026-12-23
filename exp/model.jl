# =============================================================================
#  model.jl  --  the instance type of the experiments and the solver settings.
#
#  An instance is a problem (ARO 2.5) with polyhedral sets, homogenised as in the paper, u = (1, ubar) in R^n1 and
#  v = (1, vbar) in R^n3:
#     min_x  c'x + max_{u in U} min_y max_{v in V(u)} v' D y
#     s.t.   v' M_i(x) u + v' B_i y + u' P_i y <= 0      for all u in U, v in V(u), i = 1..m
#            x in X = {xlo <= x <= xhi, Ax x >= bx}
#     U    = {u >= 0 : Gt u <= 0, u_1 = 1}
#     V(u) = {v >= 0 : v_1 = 1, Hv vbar + Hu ubar <= h}
#     M_i(x) = C_i + sum_l x_l A_il   (affine in x)
#  In the notation of the paper: C_i and A_il hold K_ux and K_vx, B_i holds K_vy, and P_i the body of K_uy (case IV).
#  The first-stage cost c'x is kept apart from the rows. The recourse y is free, its sign constraints -y_k <= 0 are rows
#  like all others and count in m (sign_rows in problems.jl).
# =============================================================================
using JuMP, LinearAlgebra, Printf
import MosekTools, HiGHS, SCIP

# ----- settings (set by run.jl from its options)
const CFG = Dict{Symbol,Any}(
    :threads => 4,          # MOSEK threads
    :scip_mb => 3000.0,     # SCIP memory limit in MB
)

# Wall-clock deadline (time() value) of the running method, Inf = none. Every solver call gets the remaining time.
const DEADLINE = Ref(Inf)
remaining() = DEADLINE[] - time()
tlim(cap=1e6) = max(1.0, min(cap, remaining()))

lp_opt() = optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false, "time_limit" => tlim())
big_lp_opt() = optimizer_with_attributes(MosekTools.Optimizer, "QUIET" => true,   # faster than HiGHS on large degenerate LPs
    "MSK_DPAR_OPTIMIZER_MAX_TIME" => tlim())
sdp_opt() = optimizer_with_attributes(MosekTools.Optimizer, "QUIET" => true,
    "MSK_DPAR_OPTIMIZER_MAX_TIME" => tlim(), "MSK_IPAR_NUM_THREADS" => CFG[:threads])
nlp_opt() = optimizer_with_attributes(SCIP.Optimizer, "display/verblevel" => 0,
    "limits/time" => tlim(), "limits/gap" => 1e-7, "limits/memory" => CFG[:scip_mb])

# ----- data
struct Row
    C::Matrix{Float64}                           # n3 x n1
    A::Vector{Tuple{Int,Matrix{Float64}}}        # (l, A_l)
    B::Matrix{Float64}                           # n3 x n2
    P::Matrix{Float64}                           # n1 x n2: term v_1 u'P y (u-dependent recourse), row 1 must be 0
end
Row(C, A, B) = Row(C, A, B, zeros(size(C, 2), size(B, 2)))

struct Inst
    name::String
    c::Vector{Float64}
    xlo::Vector{Float64}
    xhi::Vector{Float64}
    Ax::Matrix{Float64}
    bx::Vector{Float64}
    Gt::Matrix{Float64}                          # p x n1
    Hv::Matrix{Float64}                          # q x (n3-1)
    Hu::Matrix{Float64}                          # q x (n1-1)
    h::Vector{Float64}                           # q
    D::Matrix{Float64}                           # n3 x n2
    rows::Vector{Row}
    exact_verts::Union{Nothing,Vector{Vector{Float64}}}   # points u at which the worst case is attained, if known
    alpha_bound::Float64                         # bound on the multipliers of the inner problem (SCIP)
    meta::Dict{Symbol,Any}                       # :rball start radius of the auxiliary ball, :unit and :rball_unit money
                                                 # unit of the solves and start radius with it (see relax.jl), :Ustart start
                                                 # points in U, :full and :keep the instance in all coordinates of u and the
                                                 # coordinates that are left (see drop_dead_u in problems.jl)
end

nx(I::Inst) = length(I.c)
n1(I::Inst) = size(I.Gt, 2)
n3(I::Inst) = size(I.Hv, 2) + 1
n2(I::Inst) = size(I.D, 2)
nq(I::Inst) = length(I.h)
e1(n) = (e = zeros(n); e[1] = 1.0; e)

hasP(r::Row) = any(!iszero, r.P)
Pcols(r::Row) = [c for c in 2:size(r.P, 1) if any(!iszero, r.P[c, :])]
Mx(r::Row, x) = isempty(r.A) ? r.C : r.C .+ sum(x[l] .* A for (l, A) in r.A)
# value of a row at numeric u (vector over v):  M_i(x) u + B_i y + e_1 u'P_i y
rowvec(r::Row, x, u, y) = hasP(r) ? (Mx(r, x) * u .+ r.B * y .+ e1(size(r.C, 1)) .* (u' * r.P * y)) :
                          Mx(r, x) * u .+ r.B * y
# homogeneous V-matrix at a numeric u:  V(u) = {v >= 0 : Ht(u) v <= 0, v_1 = 1}
Ht(I::Inst, u) = hcat(-(I.h .- I.Hu * u[2:end]), I.Hv)
linrows(I::Inst) = [r for r in 1:nq(I) if all(iszero, I.Hu[r, :])]   # rows of V without u
# a row or the objective that does not see vbar: its multiplier is a scalar
vfree(r::Row) = all(iszero, r.C[2:end, :]) && all(iszero, r.B[2:end, :]) &&
                all(all(iszero, A[2:end, :]) for (_, A) in r.A)
objfree(I::Inst) = all(iszero, I.D[2:end, :])
# k if the row is the sign constraint -y_k <= 0 (see sign_rows in problems.jl), else 0
function signrow(r::Row)
    (all(iszero, r.C) && isempty(r.A) && !hasP(r) && all(iszero, r.B[2:end, :])) || return 0
    ks = findall(!iszero, r.B[1, :])
    return (length(ks) == 1 && r.B[1, ks[1]] == -1) ? ks[1] : 0
end
numval(v) = v isa Number ? float(v) : value(v)       # value of a JuMP variable or of a constant

function addX!(md, I::Inst)                         # the variables x in X
    @variable(md, I.xlo[l] <= x[l=1:nx(I)] <= I.xhi[l])
    isempty(I.bx) || @constraint(md, I.Ax * x .>= I.bx)
    return x
end

# all k-subsets of 1:n
function combos(n, k)
    out = Vector{Vector{Int}}()
    c = collect(1:k)
    k == 0 && return [Int[]]
    while true
        push!(out, copy(c))
        i = k
        while i >= 1 && c[i] == n - k + i
            i -= 1
        end
        i == 0 && return out
        c[i] += 1
        for j in i+1:k
            c[j] = c[j-1] + 1
        end
    end
end

# run f with a time limit of tl seconds: its result, or nothing if it fails
function limited(f, tl)
    DEADLINE[] = time() + tl
    r = try
        f()
    catch e
        @warn "method failed" exception = (e, catch_backtrace())
        nothing
    end
    DEADLINE[] = Inf
    return r
end
