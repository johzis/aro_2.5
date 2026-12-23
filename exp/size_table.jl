# =============================================================================
#  size_table.jl  --  the size of the programs of every instance of the tables: order of the largest block and number of
#  linear constraints, the sign constraints on the entries included. The programs are built and not solved.
#
#     julia --project=. exp/size_table.jl <output file>          (from the root of the repository)
#
#  One line per instance: problem, size, case, m, then block and constraints of dense, affine, sparse and of the hub chain
#  with the radius at the levels p = 1, ceil(m/2) and m - 1. The hub takes the smallest branches first.
# =============================================================================
for f in ("model.jl", "problems.jl", "relax.jl")
    include(joinpath(@__DIR__, f))
end

function sizes(I, L; kw...)
    h = relax_once(I, L; solve=false, kw...)
    # every block is one constraint of the model, and no linear one
    return "$(maximum(length.(h.blocks))) $(num_constraints(h.md; count_variable_in_set_constraints=true) - length(h.blocks))"
end

open(ARGS[1], "w") do io
    println(io, "problem size case m | dense | affine | sparse | hub p = 1 | hub p = ceil(m/2) | hub p = m - 1")
    for (problem, range) in (("valentine", 3:6), ("newsvendor", 3:6), ("temporal", 2:5)), size in range, case in CASES
        I = instance(problem, size, case)
        L, m = layout(I), length(I.rows)
        order = reverse(sort(branches(L); by=j -> -length(L.brbase[j])))
        cells = [sizes(I, L; hub=branches(L)), sizes(I, layout(I; aff=true); aff=true), sizes(I, L)]
        append!(cells, [sizes(I, L; hub=order[1:p], r=1.0) for p in (1, cld(m, 2), m - 1)])     # r = 1.0: (T_p) is imposed
        println(io, "$problem $size $case m=$m | ", join(cells, " | "))
        flush(io)
    end
end
