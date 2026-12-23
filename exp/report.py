#!/usr/bin/env python3
"""report.py -- reads the CSVs of exp/run.jl and writes the numbers behind the experiments section.

    python3 exp/report.py [results dir]                      (default exp/results)

Writes into <results dir>/report/:
  table_<problem>.tex   the three tables of the results
  text.txt              every number that the text of the results section quotes
  check.txt             the checks of a run: order and monotonicity of the values, loss <= gap, number of levels,
                        everything without a certified value, jobs that did not finish. Ends with the number of violations

Gap: distance of a bound to the exact value, loss: distance of the real worst-case cost of a decision to the exact
value, both in percent of the absolute exact value. Where the exact value is not proven its lower bound is the
reference, so the numbers are upper bounds.
The loss of a method is never larger than its gap, since its bound is at least the real cost of its own decision. Where
the real cost of the decision is not solved to optimality, the loss is therefore the smaller one of the gap of the same
method (for a chain: the gap at the level where it ends) and the loss at the certified upper bound of the real cost.
The two-stage model has no gap in this sense, there the certified upper bound is used.
Marks in the tables: dagger at a case = the exact value is not proven, its lower bound is the reference. Star in a loss
column = the real cost of the decision is not solved to optimality, the loss is the upper bound described above. Double
dagger at a level = the chain ended before it was within 0.1 % of the dense value (time limit, no certified candidate or
no dense value), the numbers are those of its last certified level.
"""
import contextlib, csv, io, math, re, sys
from collections import defaultdict
from pathlib import Path

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
PROBLEMS = ["valentine", "newsvendor", "temporal"]
CASES = ["0", "I", "IV"]
VARIANTS = ["trace", "rows"]      # the chain variants, in the tables "hub with radius" and "hub with rows"
TOL = 1e-4                        # relative tolerance of the checks, that of the nesting check in chain.jl
STOP = 1e-3                       # a chain ends within 0.1 % of the dense value


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load():
    """(problem, size, case) -> list of rows, over all CSVs of the results directory"""
    data = defaultdict(list)
    for p in PROBLEMS:
        for path in sorted((RES / p).glob("*.csv")):
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    data[(r["problem"], r["size"], r["case"])].append(r)
    return data


def ordered(data):
    return sorted(data, key=lambda k: (PROBLEMS.index(k[0]), int(k[1]), CASES.index(k[2])))


def first(rows, quantity, **match):
    """the first row of this quantity, outside the chains if no variant is given"""
    match = {"variant": "", **match}
    return next((r for r in rows if r["quantity"] == quantity and all(r[k] == v for k, v in match.items())), None)


def pct(v, ref):
    return 100 * (v - ref) / abs(ref) if math.isfinite(v) and math.isfinite(ref) and ref != 0 else math.nan


def fmt(v, d=2):
    return "--" if not math.isfinite(v) else f"{v:.{d}f}"


def reference(rows):
    """exact value (proven if the exact method closes, status OPTIMAL) or its lower bound: (value, proven)"""
    ex = first(rows, "exact")
    if ex is None:
        return math.nan, False
    if ex["status"] == "OPTIMAL":
        return fl(ex["value"]), True
    return fl(ex["lb"]), False


def chain_stages(rows, v):
    """all levels of a chain variant and the certified ones"""
    st = sorted((r for r in rows if r["quantity"] == "stage" and r["variant"] == v), key=lambda r: int(r["stage"]))
    return st, [r for r in st if r["status"] == "OPTIMAL"]


def val(rows, quantity):
    r = first(rows, quantity)
    return fl(r["value"]) if r is not None and r["status"] == "OPTIMAL" else math.nan


def loss(r, ref, gap=math.nan):
    """loss from a row of a real cost. If this evaluation is not OPTIMAL its value is only a certified upper bound, and
    the loss is the smaller one of the loss at this bound and the gap of the same method (none for the two-stage model)"""
    if r is None:
        return math.nan
    x = pct(fl(r["value"]), ref)
    return x if r["status"] == "OPTIMAL" else min((v for v in (x, gap) if math.isfinite(v)), default=math.nan)


def number_of_levels(p, s, c):
    """m + 1: the branches of an instance, level p has p of them in the hub (sign constraints are rows of the problem)"""
    s = int(s)
    return 1 + {"valentine": s * s + 3 * s, "newsvendor": 2 * s if c == "0" else 7 * s, "temporal": 2 * s if c == "0" else 5 * s}[p]


def name(k):
    return " ".join(k)


def stop_row(rows, v):
    return first(rows, "stop", variant=v)


# ----- LaTeX: the tables
TEXSIZE = {"valentine": "n", "newsvendor": "J", "temporal": "s"}
STAR, DAGGER, DDAGGER = "$^*$", "$^{\\dagger}$", "$^{\\ddagger}$"


def tx(v, d=2):
    """number of a table: -- if not certified, no negative zero"""
    if not math.isfinite(v):
        return "--"
    v = 0.0 if abs(v) < 0.5 * 10 ** -d else v
    return f"{v:.{d}f}".replace("-", "$-$")


TEXSPEC = r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll|r|rr|rr|rr|rrr|rrr@{}}"
TEXHEADER = (r" & & two-stage & \multicolumn{2}{c|}{dense} & \multicolumn{2}{c|}{affine} &" "\n"
             r" \multicolumn{2}{c|}{sparse} & \multicolumn{3}{c|}{hub with radius} &" "\n"
             r" \multicolumn{3}{c@{}}{hub with rows}\\" "\n"
             r" & case & loss & gap & loss & gap & loss & gap & loss & gap & loss & level & gap & loss &" "\n"
             r" level\\")


def chain_end(rows, v, dense):
    """the level where a chain ends: the first certified level within 0.1 % of the dense value, else the last certified
    one. Returns (row of the level or None, whether it is within 0.1 % of the dense value)."""
    _, ok = chain_stages(rows, v)
    if not ok:
        return None, False
    hit = [r for r in ok if math.isfinite(dense) and fl(r["value"]) <= dense + STOP * abs(dense)]
    return (hit[0], True) if hit else (ok[-1], False)


def loss_cell(r, ref, gap=math.nan):
    """loss from a row of a real cost (see loss), with a star if this evaluation is not OPTIMAL, -- if there is no value"""
    x = loss(r, ref, gap)
    return tx(x) + (STAR if r["status"] != "OPTIMAL" else "") if math.isfinite(x) else "--"


def plan_open(rows):
    """the two-stage plan is only the best one found"""
    r = first(rows, "twostage_plan")
    return r is not None and r["status"] != "OPTIMAL"


def tex_problem(data, p):
    """the table of one problem, columns and marks as described at the top. Gaps are printed only for certified values."""
    print("\n".join([TEXSPEC, "\\hline", TEXHEADER, "\\hline"]))
    last = None
    for k in ordered(data):
        if k[0] != p:
            continue
        _, s, c = k
        rows = data[k]
        ref, proven = reference(rows)
        g = lambda q: tx(pct(val(rows, q), ref))
        lc = lambda m: loss_cell(first(rows, "real_" + m), ref, pct(val(rows, m), ref))
        two = "" if c == "0" else loss_cell(first(rows, "twostage_real"), ref)
        line = ((f"${TEXSIZE[p]}={s}$" if s != last else "") + f" & {c}" + ("" if proven else DAGGER) + f" & {two}"
                f" & {g('dense')} & {lc('dense')} & {g('affine')} & {lc('affine')} & {g('sparse')} & {lc('sparse')}")
        dense, total = val(rows, "dense"), number_of_levels(p, s, c)
        for v in VARIANTS:
            end, hit = chain_end(rows, v, dense)
            if end is None:
                line += " & -- & -- & --"
                continue
            gap = pct(fl(end["value"]), ref)
            line += (f" & {tx(gap)} & {loss_cell(first(rows, 'real_stage', variant=v, stage=end['stage']), ref, gap)} & "
                     f"{end['stage']}/{total}{'' if hit else DDAGGER}")
        print(line + " \\\\")
        last = s
    print("\\hline\n\\end{tabular*}")


# ----- the numbers of the text of the results section
def rng(v, d=1):
    v = [x for x in v if math.isfinite(x)]
    return f"{min(v):.{d}f} to {max(v):.{d}f} %" if v else "--"


def largest(pairs):
    """(value, where) of the largest finite absolute value"""
    pairs = [(abs(v), w) for v, w in pairs if math.isfinite(v)]
    return max(pairs) if pairs else (math.nan, "no instance")


def text(data):
    ks = ordered(data)
    print("Numbers of the text of the results section. Gaps and losses in percent of the absolute exact value.")
    print("\n-- Value of the second-stage uncertainty: loss of the two-stage model, cases I and IV")
    for p in PROBLEMS:
        L = [(pct(fl((first(data[k], "twostage_real") or {}).get("value")), reference(data[k])[0]), name(k)) for k in ks if k[0] == p and k[2] != "0"]
        print(f"{p:11s} {rng([v for v, _ in L])}   (" + ", ".join(f"{w.split(' ', 1)[1]}: {fmt(v)}" for v, w in L) + ")")
    print("two-stage plan not solved to optimality (best plan found): " + (", ".join(name(k) for k in ks if plan_open(data[k])) or "none"))
    print("real cost of the two-stage plan not solved to optimality: " +
          (", ".join(name(k) for k in ks if (first(data[k], "twostage_real") or {"status": "OPTIMAL"})["status"] != "OPTIMAL") or "none"))
    margin = []
    for k in ks:
        if k[2] == "0":
            continue
        t, d = first(data[k], "twostage_real") or {}, first(data[k], "real_dense") or {}
        # the real cost of the dense decision is at most its certified upper bound and at most the dense value
        up = min((v for v in (fl(d.get("value")), val(data[k], "dense")) if math.isfinite(v)), default=math.nan)
        margin.append((100 * (fl(t.get("lb")) - up) / abs(reference(data[k])[0]), name(k)))
    worse = [m for m in margin if m[0] > 0]
    print(f"real cost of the two-stage plan (certified lower bound) above that of the dense decision (certified upper bound) in {len(worse)} of "
          f"{len(margin)} instances" + (f", smallest margin {min(worse)[0]:.2f} % ({min(worse)[1]})" if worse else "") +
          ", not in: " + (", ".join(w for m, w in margin if not m > 0) or "none"))

    print("\n-- Sparse relaxation and affine policy")
    differ, agree = [], []
    for k in ks:
        a, s = val(data[k], "affine"), val(data[k], "sparse")
        if a > s + 1e-5 * max(1.0, abs(s)):
            differ.append(name(k))
        else:
            agree.append(((a - s) / abs(s), name(k)))
    print("affine above sparse by more than 1e-5 (relative) in: " + (", ".join(differ) or "no instance"))
    d = largest(agree)
    print(f"largest relative difference of the two values in the other {len(agree)} instances: {d[0]:.2e} ({d[1]})")
    print("case 0, the values of Xu and Burer:")
    for k in ks:
        a, d = val(data[k], "affine"), val(data[k], "dense")
        if k == ("newsvendor", "3", "0"):
            print(f"  {name(k):18s} affine {a:.2f}, dense {d:.2f}")
        elif k[0] == "temporal" and k[2] == "0":
            s = int(k[1])
            print(f"  {name(k):18s} affine {a:.6f}, s = {s}   dense {d:.6f}, (sqrt(s)+s)/2 = {(math.sqrt(s) + s) / 2:.6f}")

    print("\n-- Hub hierarchy")
    for p in PROBLEMS:
        D = [((val(data[k], "sparse") - val(data[k], "dense")) / abs(val(data[k], "dense")) * 100, name(k)) for k in ks if k[0] == p]
        d = largest(D)
        print(f"{p:11s} sparse against dense, percent of the dense value: at most {d[0]:.3f} % ({d[1]})")
    print("levels where the chains end (level/number of levels m + 1), gap at level 0 and at the end:")
    for k in ks:
        ref, dense, total = reference(data[k])[0], val(data[k], "dense"), number_of_levels(*k)
        for v in VARIANTS:
            _, ok = chain_stages(data[k], v)
            end, hit = chain_end(data[k], v, dense)
            if end is None:
                print(f"  {name(k):18s} {v:6s} no certified level")
                continue
            stop = stop_row(data[k], v)
            print(f"  {name(k):18s} {v:6s} {end['stage'] + '/' + str(total):>6s}  gap {fmt(pct(fl(ok[0]['value']), ref)) if ok[0]['stage'] == '0' else '--':>8s} -> "
                  f"{fmt(pct(fl(end['value']), ref)):>8s}" + ("" if hit else f"   ENDED BEFORE THE DENSE VALUE: {stop['info'] if stop else 'last level or killed'}"))
    print("gap level by level:")
    for k in ks:
        ref = reference(data[k])[0]
        for v in VARIANTS:
            _, ok = chain_stages(data[k], v)
            if len(ok) > 1:
                print(f"  {name(k):18s} {v:6s} " + " ".join(f"{r['stage']}:{pct(fl(r['value']), ref):.2f}" for r in ok))

    print("\n-- Rows and radius")
    worst = (-math.inf, "")
    for k in ks:
        x = [{r["stage"]: fl(r["value"]) for r in chain_stages(data[k], v)[1]} for v in VARIANTS]
        worst = max([worst] + [((x[1][p] - x[0][p]) / abs(x[0][p]), f"{name(k)} level {p}") for p in x[0] if p in x[1]])
    print(f"value of the chain with rows above that with the radius, largest relative excess at a level that both reach: {worst[0]:.1e} ({worst[1]})")
    print("gap at level 0:")
    print(f"  {'':18s} {'Lambda_Sigma':>12s} {'sparse':>9s} {'radius':>9s} {'rows':>9s} {'dense':>9s}   (sparse - radius)/|sparse|   levels radius, rows")
    changed = []
    for k in ks:
        ref, sp, dense = reference(data[k])[0], val(data[k], "sparse"), val(data[k], "dense")
        z = {v: next((fl(r["value"]) for r in chain_stages(data[k], v)[1] if r["stage"] == "0"), math.nan) for v in VARIANTS}
        rel = (sp - z["trace"]) / abs(sp)
        if math.isfinite(rel) and abs(rel) > 1e-5:
            changed.append(f"{name(k)} ({rel:.1e})")
        ends = [(chain_end(data[k], v, dense)[0] or {"stage": "--"})["stage"] for v in VARIANTS]
        print(f"  {name(k):18s} {fl((first(data[k], 'Lambda') or {}).get('value')):12.5g} {fmt(pct(sp, ref)):>9s} {fmt(pct(z['trace'], ref)):>9s} "
              f"{fmt(pct(z['rows'], ref)):>9s} {fmt(pct(dense, ref)):>9s}   {f'{rel:.1e}' if math.isfinite(rel) else '--':>22s}   {ends[0]:>12s}, {ends[1]}")
    print("the trace bound changes the value at level 0 by more than 1e-5 (relative) in: " + (", ".join(changed) or "no instance"))


# ----- checks
def check(data):
    """prints every violation, returns their number"""
    bad = 0

    def report(kind, k, what):
        nonlocal bad
        bad += kind == "VIOLATION"
        print(f"{kind:9s} {name(k):18s} {what}")

    biggest = defaultdict(lambda: (0.0, ""))

    def below(k, label, a, b):
        """a <= b up to TOL, relative"""
        if not (math.isfinite(a) and math.isfinite(b)):
            return
        d = (a - b) / max(1.0, abs(b))
        kind = re.sub(r" \d+", "", label)
        if d > biggest[kind][0]:
            biggest[kind] = (d, name(k))
        if d > TOL:
            report("VIOLATION", k, f"{label}: {a:.8g} above {b:.8g} (relative {d:.1e})")

    levels = {}
    sizes = RES / "sizes.txt"
    if sizes.exists():
        for line in sizes.read_text().split("\n")[1:]:
            w = line.split()
            if w:
                levels[(w[0], w[1], w[2])] = int(w[3].split("=")[1]) + 1
    else:
        print("no sizes.txt: the number of levels is not compared with size_table.jl")
    for k in ordered(data):
        rows = data[k]
        ref, proven = reference(rows)
        dense, sparse, affine = val(rows, "dense"), val(rows, "sparse"), val(rows, "affine")
        # everything without a certified value
        for q in ("exact", "twostage_plan", "twostage_real", "sparse", "dense", "affine", "real_sparse", "real_dense", "real_affine"):
            r = first(rows, q)
            if r is None:
                if not (k[2] == "0" and q.startswith("twostage")):
                    report("VIOLATION" if q in ("exact", "sparse", "dense", "affine") else "OPEN", k, f"no row {q}")
            elif r["status"] != "OPTIMAL":
                report("OPEN", k, f"{q}: {r['status']}, value {r['value'] or '--'}, lower bound {r['lb'] or '--'}")
        # order of the values
        below(k, "exact <= dense", ref, dense)
        below(k, "dense <= sparse", dense, sparse)
        below(k, "sparse <= affine", sparse, affine)
        if affine > sparse + TOL * max(1.0, abs(sparse)):
            report("NOTE", k, f"affine {affine:.8g} above sparse {sparse:.8g}")
        for v in VARIANTS:
            st, ok = chain_stages(rows, v)
            if not st:
                report("VIOLATION", k, f"chain {v}: no level")
                continue
            prev = math.nan
            for r in ok:
                x, lab = fl(r["value"]), f"{v} level {r['stage']}"
                below(k, f"exact <= {lab}", ref, x)
                below(k, f"{lab} <= sparse", x, sparse)
                if v == "trace":                     # the rows can also tighten the dense lift
                    below(k, f"dense <= {lab}", dense, x)
                below(k, f"{lab} not above the level before", x, prev)
                prev = x
            if v == "rows" and ok and math.isfinite(dense) and fl(ok[-1]["value"]) < dense - TOL * abs(dense):
                report("NOTE", k, f"rows: the last level {ok[-1]['value']} is below the dense value {dense:.10g} without rows")
            nb = [r for r in rows if r["quantity"] == "cand" and r["variant"] == v]
            un = [r for r in nb + st if r["status"] != "OPTIMAL"]
            if un:
                cnt = defaultdict(int)
                for r in un:
                    cnt[r["status"]] += 1
                report("NOTE", k, f"chain {v}: {len(un)} of {len(nb)} candidates and {len(st)} levels not certified: " +
                       ", ".join(f"{n} {s}" for s, n in sorted(cnt.items())))
            end, hit = chain_end(rows, v, dense)
            if not hit:
                stop = stop_row(rows, v)
                report("OPEN", k, f"chain {v} ended at level {end['stage'] if end else '--'} before the dense value: {stop['info'] if stop else 'no stop row'}")
            if end is not None and first(rows, "real_stage", variant=v, stage=end["stage"]) is None:
                report("VIOLATION", k, f"chain {v}: no real cost of the decision at level {end['stage']}")
            r = first(rows, "real_stage", variant=v)
            if r is not None:
                if r["status"] != "OPTIMAL":
                    report("OPEN", k, f"real cost of the last decision of chain {v}: {r['status']}, value {r['value']}, lower bound {r['lb']}")
                elif end is not None:
                    below(k, "loss <= gap at the end of a chain", fl(r["value"]), fl(end["value"]))
        # loss <= gap, exact <= real cost
        for q, x in (("real_sparse", sparse), ("real_dense", dense), ("real_affine", affine)):
            r = first(rows, q)
            if r is not None and r["status"] == "OPTIMAL":
                below(k, "loss <= gap", fl(r["value"]), x)
                below(k, "exact <= real cost", ref, fl(r["value"]))
        # number of levels
        n, d = number_of_levels(*k), first(rows, "dense")
        if k in levels and levels[k] != n:
            report("VIOLATION", k, f"{n} levels, size_table.jl has m + 1 = {levels[k]}")
        if d is not None and d["hub"] and len(d["hub"].split()) != n:
            report("VIOLATION", k, f"{n} levels, the dense lift has {len(d['hub'].split())} branches")
    for f in sorted(RES.glob("*/*.done")):
        if not f.read_text().startswith("finished"):
            print(f"OPEN      {f.relative_to(RES)}: {f.read_text().strip()}")
    print("\nlargest excess per check (relative):")
    for kind, (d, w) in sorted(biggest.items()):
        print(f"  {kind:45s} {d:.1e}  {w}")
    print(f"\n{len(data)} instances, {bad} violations (tolerance {TOL:g})")
    return bad


def captured(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*a)
    return buf.getvalue()


def main():
    data = load()
    d = RES / "report"
    d.mkdir(exist_ok=True)
    for p in PROBLEMS:
        if any(k[0] == p for k in data):
            (d / f"table_{p}.tex").write_text(captured(tex_problem, data, p))
    (d / "text.txt").write_text(captured(text, data))
    chk = captured(check, data)
    (d / "check.txt").write_text(chk)
    print(f"written to {d}: {', '.join(sorted(f.name for f in d.iterdir()))}. {chk.strip().split(chr(10))[-1]}")


main()
