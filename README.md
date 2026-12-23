# ARO2.5

Code for the numerical experiments of the paper

> J. Zischg, M. Gabl, I. Bomze: *A copositive reformulation hierarchy for 2.5-stage adjustable robust optimization problems*.

For three problems (Valentine's Day, newsvendor, temporal network) in the cases 0, I and IV the code computes the exact
value, the two-stage ARO model, the affine policy, the sparse relaxation, the dense lift and the hub chains that lead from
the sparse relaxation to the dense lift, together with the real worst-case cost of the first-stage decision of each method.
The conic programs are solved on the level of doubly nonnegative matrices and in the reduced coordinates of the paper. All
instance data is fixed and written out in `exp/problems.jl` and `exp/data_valentine.jl`, nothing is random.

## Requirements

- Julia (the paper used version 1.13) with the packages of `Project.toml`, versions in `Manifest.toml`: JuMP,
  MosekTools, HiGHS, SCIP.
- A MOSEK license. MOSEK solves the conic programs and the large linear programs, HiGHS the small linear programs and
  SCIP the global worst-case problems (case IV).
- Python 3 (standard library only) for the scripts `exp/*.py`. `plot.py` also needs `pdflatex` with
  the packages pgfplots and sansmath.

## Installation

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Files

| File | What |
|---|---|
| `exp/model.jl` | the instance type (problem (ARO 2.5) with polyhedral sets), solver settings |
| `exp/problems.jl`, `exp/data_valentine.jl` | the instances of the three problems and their two-stage models |
| `exp/exact.jl` | exact value and real worst-case cost of a decision |
| `exp/relax.jl` | every conic program: sparse relaxation, levels of the hierarchy, dense lift, affine policy |
| `exp/chain.jl` | bounds on the multipliers and radius of the trace bound by linear programs, greedy hub chains |
| `exp/run.jl` | one instance in, one CSV out (options, columns and quantities in its header) |
| `exp/bench.py` | all runs of the paper, one process each, with the time and memory limits, restartable |
| `exp/size_table.jl` | size of the programs: order of the largest block and number of linear constraints |
| `exp/report.py` | the tables, the numbers of the text and the checks of a run, from the CSVs |
| `exp/plot.py` | the figures of the hub chains |

## Reproducing the tables and figures

From the root of this repository:

```bash
python3 exp/bench.py       # all runs, in exp/results/. Writes the sizes of the programs to sizes.txt, the tables,
                           # the numbers of the text and the checks to report/
python3 exp/plot.py        # the two figures of the hub chains, in exp/results/figures/
```

The limits (five minutes per program, twenty minutes per chain, 14 GB of memory) and the number of threads are set in
`exp/bench.py`. An interrupted run continues when it is started again. Runs that end at a time limit can give slightly
different values on another machine.

A single instance with all methods:

```bash
julia --project=. exp/run.jl newsvendor 3 I exp/results/newsvendor/3_I.csv
```

`problem` is `valentine`, `newsvendor` or `temporal`, and `case` is `0`, `I` or `IV`.
