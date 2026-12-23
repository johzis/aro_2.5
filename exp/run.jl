# =============================================================================
#  run.jl  --  one instance in, one CSV out. Every method minimises over x.
#
#     julia --project=. exp/run.jl <problem> <size> <case> <out.csv> [key=value ...]      (from the root of the repository)
#     e.g.  julia --project=. exp/run.jl newsvendor 3 I exp/results/newsvendor/3_I.csv
#
#  problem, size, case: see problems.jl. Options:
#     parts=exact,twostage,sparse,dense,affine,trace,rows   what to compute (default: all). trace = the hub chain with
#                   the trace bound (T_p) and the computed radius, rows = the same with the rows of the refined
#                   formulation and the bounds Lambda_i and Lambda_Sigma
#     tl=300        time limit in seconds of one method and of one conic program of a chain
#     budget=1200   time budget in seconds of one chain, no new program is started after it
#     vopt=..       the proven exact value for the nesting check of the chains (-Inf: none). Default: the exact value of
#                   this run if it is proven, else -Inf
#     vdense=..     the dense value: a chain ends at the first certified level within 0.1 % of it. Default: the dense
#                   value of this run if it is certified, else the chain runs to the last level or the budget
#     threads=4     MOSEK threads
#     scip_mb=3000  SCIP memory limit in MB
#
#  Columns: problem, size, case, quantity, variant (trace or rows, chains only), stage (level of the chain), hub, k (see
#  the quantities), value, lb, status, x (the decision), info (how the value was obtained).
#  Quantities:
#     exact          value = certified upper bound, lb = lower bound (equal if status OPTIMAL)
#     twostage_plan  optimal value of the two-stage ARO model, cases I and IV, see twostage_model in problems.jl
#     twostage_real  real worst-case cost of its decision
#     sparse         the sparse relaxation (SPARSE)
#     dense          the dense lift (CP-r) with the trace bound (T) at the computed radius
#     affine         the affine policy (AARC-COP)
#     real_sparse, real_dense, real_affine   real worst-case cost of their decisions (value = certified upper bound, lb)
#     Lambda         Lambda_Sigma, the bound on the sum of the weights, info lists the single bounds Lambda_i
#     radius         the radius of the trace bound
#     stage          value of level p of a chain, hub = the branches in the hub (0 = objective, i = constraint i, the
#                    sign constraints -y_k <= 0 are the last n_y constraints), status UNCERTIFIED(..) if the value
#                    contradicts the nesting
#     cand           a candidate of the greedy choice of level p: the hub of level p - 1 plus branch k
#     stop           why a chain ended before the last level (within 0.1 % of vdense, budget, no certified candidate)
#     real_stage     real worst-case cost of the decision of the last certified level of a chain
#     done           the end of the file
#  The conic programs (sparse, dense, affine, stage, cand) are solved on the level of doubly nonnegative matrices.
# =============================================================================
for f in ("model.jl", "problems.jl", "exact.jl", "relax.jl", "chain.jl")
    include(joinpath(@__DIR__, f))
end

const PARTS = ["exact", "twostage", "sparse", "dense", "affine", "trace", "rows"]
const COLS = ["problem", "size", "case", "quantity", "variant", "stage", "hub", "k", "value", "lb", "status", "x", "info"]
col(name) = findfirst(==(name), COLS)

num(v) = isnan(v) ? "" : @sprintf("%.10g", v)
hubstr(G) = join(G .- 1, " ")                       # layout branch j = paper index j - 1

# the decisions of another CSV of the instance with their real costs (sparse, dense, affine), for real! in main
function preload_seen!(seen, path)
    rs = Dict{String,Vector{SubString{String}}}()
    for line in Iterators.drop(eachline(path), 1)
        f = split(line, ","; limit=length(COLS))       # only the last column (info, quoted) may contain commas
        length(f) == length(COLS) && (rs[f[col("quantity")]] = f)
    end
    pf(v) = isempty(v) ? NaN : parse(Float64, v)
    for name in ("sparse", "dense", "affine")
        (haskey(rs, name) && haskey(rs, "real_" * name) && !isempty(rs[name][col("x")])) || continue
        rc = rs["real_"*name]
        push!(seen, (name * " in " * basename(path), parse.(Float64, split(rs[name][col("x")], ";")),
            (val=pf(rc[col("value")]), lb=pf(rc[col("lb")]), status=String(rc[col("status")]))))
    end
end

function compile_first()                            # so that the time limits do not contain the compilation
    W = instance("temporal", 2, "IV")
    LW = layout(W)
    limited(() -> (relax(W; L=LW); relax(W; hub=branches(LW), L=LW); relax(W; aff=true)), 300.0)
    limited(() -> exact(W), 20.0)
    W1 = instance("temporal", 2, "I")
    limited(() -> real_cost(W1, exact(W1).x), 120.0)
end

function main(args)
    problem, size, case, out = args[1], parse(Int, args[2]), args[3], args[4]
    opt = Dict(String(k) => String(v) for (k, v) in (split(a, "="; limit=2) for a in args[5:end]))
    known = ("parts", "tl", "budget", "vopt", "vdense", "threads", "scip_mb")
    all(in(known), keys(opt)) || error("unknown option in $(join(keys(opt), ", "))")
    float_opt(k, default) = haskey(opt, k) ? parse(Float64, opt[k]) : default
    parts = split(get(opt, "parts", join(PARTS, ",")), ",")
    all(in(PARTS), parts) || error("unknown part in $(join(parts, ","))")
    tl, budget = float_opt("tl", 300.0), float_opt("budget", 1200.0)
    haskey(opt, "threads") && (CFG[:threads] = parse(Int, opt["threads"]))
    haskey(opt, "scip_mb") && (CFG[:scip_mb] = parse(Float64, opt["scip_mb"]))
    I = instance(problem, size, case)
    L = layout(I)
    println("=== ", I.name, ": n_u = ", n1(I), ", n_v = ", n3(I), ", n_y = ", n2(I), ", m = ", length(I.rows),
        ", dense lift of order ", length(L.base))
    compile_first()
    mkpath(dirname(out))
    io = open(out, "w")
    println(io, join(COLS, ","))
    # one result row
    function row(quantity; variant="", stage="", hub="", k="", value=NaN, lb=NaN, status="", x=nothing, info="")
        println(io, join([problem, size, case, quantity, variant, stage, hub, k, num(value), num(lb), status,
                x === nothing ? "" : join([@sprintf("%.10g", v) for v in x], ";"), "\"" * replace(info, "\"" => "'") * "\""], ","))
        flush(io)
        println(Libc.strftime("%Y-%m-%d %H:%M:%S  ", time()), join([quantity, variant, stage, hub, num(value), status], "  "))
        flush(stdout)
    end
    # real cost of a decision. A decision equal to an earlier one of this run or to the sparse, dense or affine decision
    # in the other CSVs of the instance (<size>_<case>.csv, <size>_<case>_affine.csv) is not evaluated again.
    seen = Tuple{String,Vector{Float64},Any}[]
    base = replace(out, r"(_(trace|rows|affine))?\.csv$" => "")
    for f in (base * ".csv", base * "_affine.csv")
        f != out && isfile(f) && preload_seen!(seen, f)
    end
    function real!(name, h; tags...)
        (h !== nothing && h.status == "OPTIMAL" && h.x !== nothing) || return
        k = findfirst(s -> maximum(abs, s[2] .- h.x) <= 1e-4 * max(1.0, maximum(abs, h.x)), seen)
        if k !== nothing
            rc = seen[k][3]
            return row("real_" * name; value=rc.val, lb=rc.lb, status=rc.status, info="same decision as " * seen[k][1], tags...)
        end
        rc = limited(() -> real_cost(I, h.x), tl)
        rc === nothing && return row("real_" * name; status="FAILED", tags...)
        row("real_" * name; value=rc.val, lb=rc.lb, status=rc.status, info=rc.info, tags...)
        push!(seen, (name, h.x, rc))
    end

    vopt, vdense = float_opt("vopt", -Inf), float_opt("vdense", nothing)
    if "exact" in parts
        ex = limited(() -> exact(I), tl)
        ex === nothing ? row("exact"; status="FAILED") :
        row("exact"; value=ex.val, lb=ex.lb, status=ex.status, x=ex.x, info=ex.info)
        !haskey(opt, "vopt") && ex !== nothing && ex.status == "OPTIMAL" && (vopt = ex.val)
    end
    if "twostage" in parts && case != "0"
        model2, xmap = twostage_model(problem, size, case)
        plan = limited(() -> exact(model2), tl)
        if plan === nothing || plan.x === nothing
            row("twostage_plan"; status="FAILED")
        else
            x = xmap(plan.x)
            row("twostage_plan"; value=plan.val, lb=plan.lb, status=plan.status, x=x, info=plan.info)
            rc = limited(() -> real_cost(I, x), tl)             # the evaluation has its own time limit
            rc === nothing ? row("twostage_real"; status="FAILED") :
            row("twostage_real"; value=rc.val, lb=rc.lb, status=rc.status, info=rc.info)
        end
    end
    if any(in(parts), ("dense", "trace", "rows"))
        B = limited(() -> bounds(I, L), 4tl)
        B === nothing && error("the bounds and the radius could not be computed")
        row("Lambda"; value=B.Lam, status=isfinite(B.Lam) ? "OPTIMAL" : "INFINITE", info=B.info)
        row("radius"; value=B.r, status=isfinite(B.r) ? "OPTIMAL" : "INFINITE")
    end
    for name in ("sparse", "dense", "affine")
        name in parts || continue
        h = limited(() -> name == "sparse" ? relax(I; L=L) : name == "dense" ? relax(I; hub=branches(L), r=B.r, L=L) : relax(I; aff=true), tl)
        hub = name == "dense" ? hubstr(branches(L)) : ""
        h === nothing ? row(name; hub=hub, status="FAILED") : row(name; hub=hub, value=h.val, status=h.status, x=h.x, info=h.info)
        real!(name, h)
        name == "dense" && !haskey(opt, "vdense") && h !== nothing && h.status == "OPTIMAL" && (vdense = h.val)
    end
    for v in ("trace", "rows")
        v in parts || continue
        fin = nothing                               # the last certified level: (p, hub, result)
        function emit(q, p, G, k, h, st, info)
            q == "stage" && st == "OPTIMAL" && (fin = (p, copy(G), h))
            row(q; variant=v, stage=p, hub=hubstr(G), k=k === nothing ? "" : k - 1, value=h === nothing ? NaN : h.val,
                status=st, info=info)
        end
        chain(emit, I, L; r=B.r, rows=v == "rows" ? B.rows : nothing, vopt=vopt, tl=tl, budget=budget, vstop=vdense)
        # the decision of the level where the chain ends (its real cost gives the loss of the chain in the tables)
        fin === nothing || real!("stage", fin[3]; variant=v, stage=fin[1], hub=hubstr(fin[2]))
    end
    row("done"; status="DONE")
    close(io)
end

main(ARGS)
