"""Audit of queue jobs (tpu/queues/*.done): expected fix_eval output files, row counts, duplicate ids, log errors.
  python tpu/audit_queue_outputs.py   (run on the VM from the repository root)
"""
import collections, glob, json, os, re, shlex
R = "results_tpu"
def rows(p):
    ids = []
    for l in open(p):
        try: ids.append(json.loads(l)["id"])
        except Exception: ids.append(None)
    return ids
def expected(fn, args):
    if "_xn_rbj_" in fn: return {881, 883}
    if "_xn_" in fn: return {3852}
    if "--lang lca" in args or "_lca_" in fn: return {2360}
    if "rbimport" in fn: return {1147}
    if "rbxfile" in fn: return {344}
    if "sol1857" in args or ("--lang java" not in args and "java" not in fn): return {1857}
    return None
out, problems = [], []
qfiles = sorted(glob.glob("tpu/queues/*.done"))
jobs = []
for q in qfiles:
    for l in open(q):
        l = l.strip()
        if l and not l.startswith("#"): jobs.append((os.path.basename(q), l))
def outputs(cmd):
    """expected fix_eval output files of one queue command"""
    fs = []
    for seg in re.split(r"&&|;|\n", cmd):
        seg = seg.strip()
        try: t = shlex.split(seg)
        except ValueError: t = seg.split()
        env = {}
        while t and re.match(r"^[A-Z_]+=", t[0]):
            k, v = t[0].split("=", 1); env[k] = v; t = t[1:]
        if len(t) >= 2 and t[0] == "bash" and t[1].endswith("run_xnames.sh"):
            tag, bench, name = t[3], t[4], t[5]
            fs += [(f"{R}/bench_fix/{tag}_vwbb_xn_{name}.jsonl", seg), (f"{R}/bench_fix/{tag}_vwbb_xn_{name}_tf.jsonl", seg)]
        elif len(t) >= 2 and t[0] == "bash" and t[1].endswith("run_lca.sh"):
            fs.append((f"{R}/bench_fix/{t[3]}_vwbb_lca_{t[4]}.jsonl", seg))
        elif "fix_eval.py" in seg and "--suffix" in t and "--tag" in t:
            suf = t[t.index("--suffix") + 1]
            if "$" in suf: continue
            mode = t[t.index("--mode") + 1] if "--mode" in t else "?"
            fs.append((f"{R}/bench_fix/{t[t.index('--tag') + 1]}_{mode}{suf}.jsonl", seg))
        elif len(t) >= 9 and t[0] == "bash" and t[1].endswith("eval_branch.sh"):
            tag, name = t[4], t[8]; extra = t[9] if len(t) > 9 else ""; only = t[10] if len(t) > 10 else ""
            mode = "cad" if "transformer" in tag else "vwbb"
            fs.append((f"{R}/bench_fix/{tag}_{mode}_br_{name}.jsonl", seg + " sol1857"))
            if only != "cconly":
                fs.append((f"{R}/bench_fix/{tag}_{mode}_br_{name}_rbxfile.jsonl", seg))
                if mode == "vwbb": fs.append((f"{R}/bench_fix/{tag}_{mode}_br_{name}_rbxfile_tf.jsonl", seg))
        elif len(t) >= 7 and t[0] == "bash" and t[1].endswith("eval_lro.sh"):
            tag, name = t[4], t[7]; rb = t[8] if len(t) > 8 else ""
            fs.append((f"{R}/bench_fix/{tag}_vwbb_br_{name}.jsonl", seg + " sol1857"))
            if "rb" in rb:
                fs += [(f"{R}/bench_fix/{tag}_vwbb_br_{name}_rbxfile.jsonl", seg), (f"{R}/bench_fix/{tag}_vwbb_br_{name}_rbxfile_tf.jsonl", seg)]
            if "imp" in rb: fs.append((f"{R}/bench_fix/{tag}_vwbb_br_{name}_rbimport.jsonl", seg))
    return fs
seen = set(); n_ok = 0
for q, cmd in jobs:
    for f, seg in outputs(cmd):
        if f in seen: continue
        seen.add(f)
        if not os.path.exists(f):
            problems.append(("missing", q, f, "", seg[:160])); continue
        ids = rows(f); n = len(ids); d = n - len(set(ids))
        exp = expected(os.path.basename(f), seg)
        bad = d > 0 or (exp is not None and n not in exp) or os.path.isdir(f + ".work")
        if bad:
            problems.append(("rows" if exp and n not in exp else ("dup" if d else "work"), q, f, f"n={n} exp={sorted(exp) if exp else '?'} dup={d}", seg[:160]))
        else: n_ok += 1
work = sorted(glob.glob(f"{R}/bench_fix/*.work"))
errs = collections.Counter()
for lg in glob.glob(f"{R}/logs/*.log"):
    try: txt = open(lg, errors="ignore").read()
    except Exception: continue
    for pat in ("Traceback", "accel0", "TPU initialization failed", "Killed", "RESOURCE_EXHAUSTED"):
        if pat in txt: errs[(lg, pat)] += txt.count(pat)
print(f"jobs in .done files: {len(jobs)} ({', '.join(qfiles)}); expected output files checked: {len(seen)}; ok: {n_ok}")
print("PROBLEMS")
for p in problems: print(" | ".join(p))
print("WORK_DIRS")
for w in work: print(w, sorted(os.listdir(w)))
print("LOG_ERRORS")
for (lg, pat), c in sorted(errs.items()): print(lg, pat, c)
