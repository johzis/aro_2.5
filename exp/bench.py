#!/usr/bin/env python3
"""bench.py -- all runs of the paper: every instance of the tables in the cases 0, I and IV with exp/run.jl, one job at a
time, each in its own process.

    python3 exp/bench.py                                              (from the root of the repository)
    python3 exp/bench.py out=/tmp/try instances=temporal:2:0,temporal:2:I      a small test

Options:
    out=DIR          results directory (default exp/results)
    instances=LIST   problem:size:case,... instead of all 36 instances

First exp/size_table.jl writes sizes.txt. Then there are four jobs per instance, in this order:
    <problem>/<size>_<case>.csv          exact value, two-stage model, sparse relaxation, dense lift
    <problem>/<size>_<case>_affine.csv   affine policy
    <problem>/<size>_<case>_trace.csv    the hub chain with the trace bound (T_p) and the computed radius
    <problem>/<size>_<case>_rows.csv     the same with the rows of the refined formulation
each with the real costs of the decisions. Both chains end at the first certified level within 0.1 % of the dense value.
At the end exp/report.py writes the tables, the numbers of the text and the checks into <out>/report/.

Limits: TL seconds per program, BUDGET seconds per chain. A job is killed when it uses more than MEM_GB of memory or after
its wall-clock limit. A finished, failed or killed job leaves a .done file with the reason and is skipped when the script
is started again (delete the .done file to repeat it). Progress: bench.log in the results directory.
"""
import csv, os, signal, subprocess, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent          # root of the repository
OUT = BASE / "exp" / "results"
JULIA = ["julia", "--project=.", "--heap-size-hint=2G"]
CASES = ["0", "I", "IV"]
LEVELS = [[("temporal", 2 + k), ("newsvendor", 3 + k), ("valentine", 3 + k)] for k in range(4)]      # the largest last
TL, BUDGET, MEM_GB, THREADS, SCIP_MB = 300, 1200, 14, 7, 12000
START = 120         # seconds allowed for the start of Julia and the compilation
CHILD = None


def log(msg):
    with open(OUT / "bench.log", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def tree_rss_gb(pid):
    """memory of the process and its children"""
    out = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.split("\n")
    kids, rss, total, todo = {}, {}, 0, [pid]
    for p, pp, r in (map(int, l.split()) for l in out if l.strip()):
        kids.setdefault(pp, []).append(p)
        rss[p] = r
    while todo:
        p = todo.pop()
        total += rss.get(p, 0)
        todo += kids.get(p, [])
    return total / 1e6


def kill_child():
    if CHILD is not None and CHILD.poll() is None:
        os.killpg(CHILD.pid, signal.SIGKILL)
        CHILD.wait()


def stop(sig=None, frame=None):
    kill_child()
    log("stopped by a signal, the job that was running is repeated at the next start")
    sys.exit(1)


def rows(out):
    if not out.exists():
        return []
    with open(out, newline="") as f:
        return list(csv.DictReader(f))


def value(out, quantity):
    """the certified value of this quantity in the CSV, None if there is none"""
    return next((float(r["value"]) for r in rows(out) if r["quantity"] == quantity and r["status"] == "OPTIMAL"), None)


def run_job(out, problem, size, case, wall, **opts):
    global CHILD
    done = out.with_suffix(".done")
    if done.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    args = JULIA + ["exp/run.jl", problem, str(size), case, str(out), f"tl={TL}", f"budget={BUDGET}", f"threads={THREADS}",
                    f"scip_mb={SCIP_MB}"] + [f"{k}={v}" for k, v in opts.items()]
    log("start " + str(out.relative_to(OUT)))
    t0, why = time.time(), ""
    with open(out.with_suffix(".log"), "w") as lf:
        CHILD = subprocess.Popen(args, cwd=BASE, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        while CHILD.poll() is None and not why:
            if time.time() - t0 > wall:
                why = f"killed: wall clock {wall} s"
            elif tree_rss_gb(CHILD.pid) > MEM_GB:
                why = f"killed: memory above {MEM_GB} GB"
            time.sleep(1)
    kill_child()
    if not why:
        complete = any(r["quantity"] == "done" for r in rows(out))
        why = "finished" if CHILD.returncode == 0 and complete else f"failed: exit {CHILD.returncode}"
    done.write_text(why + "\n")
    log(f"end {out.relative_to(OUT)}: {why}")


def instance_jobs(problem, size, case):
    d, tag = OUT / problem, f"{size}_{case}"
    vals = d / f"{tag}.csv"
    run_job(vals, problem, size, case, START + 11 * TL, parts="exact,twostage,sparse,dense")
    run_job(d / f"{tag}_affine.csv", problem, size, case, START + 3 * TL, parts="affine")
    exact, dense = value(vals, "exact"), value(vals, "dense")
    opts = {"vopt": "-Inf" if exact is None else repr(exact), **({} if dense is None else {"vdense": repr(dense)})}
    for v in ("trace", "rows"):
        # the bounds, the chain within its budget (one more program may be running), the real cost of its last decision
        run_job(d / f"{tag}_{v}.csv", problem, size, case, START + 8 * TL + BUDGET, parts=v, **opts)


def main():
    global OUT
    opts = dict(a.partition("=")[::2] for a in sys.argv[1:])
    if not set(opts) <= {"out", "instances"}:
        sys.exit("unknown argument in " + " ".join(sys.argv[1:]))
    OUT = Path(opts["out"]).resolve() if "out" in opts else OUT
    inst = [(p, s, c) for level in LEVELS for p, s in level for c in CASES]
    if "instances" in opts:
        want = [(p, int(s), c) for p, s, c in (x.split(":") for x in opts["instances"].split(","))]
        if not set(want) <= set(inst):
            sys.exit("unknown instance in " + opts["instances"])
        inst = [i for i in inst if i in want]
    OUT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log(f"started: {len(inst)} instances")
    if not (OUT / "sizes.txt").exists():
        part = OUT / "sizes.part"
        subprocess.run(JULIA + ["exp/size_table.jl", str(part)], cwd=BASE, check=True)
        part.rename(OUT / "sizes.txt")
    for i in inst:
        instance_jobs(*i)
    log("all jobs done")
    subprocess.run([sys.executable, "exp/report.py", str(OUT)], cwd=BASE)


main()
