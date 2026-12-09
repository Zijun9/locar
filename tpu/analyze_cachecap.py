"""Cache-size sensitivity of the cache read-out (vwbb, tau 0.5), as a rule change: cache every identifier token of the
cross-file block (max_cache 2048 >= any block) instead of the last 256. Same-path plain (tau 2). GDN on RepoBench
rbxfile with caps 256 / 512 / 1024 / 2048; DN on rbxfile (both Sol picks, md5 split) at 256 / 2048; GDN on the 1857
CCEval items at 256 / 2048. Gains are split by whether the gold name was in the 256-slot cache (diag_rb_vs_cc.json;
diagnostic only). Wall time per job from the queue log; device memory from the job logs (rank 0).
  python tpu/analyze_cachecap.py   ->  $RESULTS/cachecap.md
"""
import glob
import hashlib
import json
import os
import re

import bench_metrics as BM
from analyze_fix import R, bucket, ci, first, rows


def load(t, name):
    p = os.path.join(R, "bench_fix", f"{t}_{name}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def md5h(i):
    return int(hashlib.md5(i.encode()).hexdigest(), 16) % 2


def rb_rows(out, plain_tf, plain_g, arms, cached):
    BM.score_rows(plain_g, "repobench")
    out.append("| metric | subset | n | plain | " + " | ".join(arms) + " |\n|---|---|---|---|" + "---|" * len(arms))
    for sub, keep in (("all", lambda i: True), ("name cached at 256", lambda i: cached.get(i) is True),
                      ("name not cached at 256", lambda i: cached.get(i) is False)):
        for k in ("prefix",):
            ids = [i for i in plain_tf if keep(i) and all(i in v[0] for v in arms.values())]
            if ids:
                out.append(f"| teacher-forced {k} | {sub} | {len(ids)} | {100 * sum(plain_tf[i][k] for i in ids) / len(ids):.1f} | "
                           + " | ".join(ci([100.0 * (v[0][i][k] - plain_tf[i][k]) for i in ids]) for v in arms.values()) + " |")
        ids = [i for i in plain_g if keep(i) and all(i in v[1] for v in arms.values())]
        for v in arms.values():
            BM.score_rows(v[1], "repobench")
        for mname, f in (("generation first-id", lambda r, i: first(r[i]["pred"], plain_g[i]["name"])), ("generation ES", lambda r, i: r[i]["es"])):
            if ids:
                out.append(f"| {mname} | {sub} | {len(ids)} | {sum(f(plain_g, i) for i in ids) / len(ids):.1f} | "
                           + " | ".join(ci([f(v[1], i) - f(plain_g, i) for i in ids]) for v in arms.values()) + " |")
    out.append("")


def main():
    diag = os.path.join(R, "diag_rb_vs_cc.json")
    cached = {r["id"]: r["name_cached"] for r in json.load(open(diag)) if r["set"] == "rb"} if os.path.exists(diag) else {}
    out = ["# Cache-size sensitivity of the cache read-out (rule: cache every identifier token of the block)\n"]
    gp, gpt = load("gdn", "vwbb_rbxfile_plain"), load("gdn", "vwbb_rbxfile_plain_tf")
    arms = {"cap 256": (load("gdn", "vwbb_rbxfile_vwbb0.5_tf"), load("gdn", "vwbb_rbxfile_vwbb0.5"))}
    for c in (512, 1024, 2048):
        a = (load("gdn", f"vwbb_rbxfile_vwbb0.5_cap{c}_tf"), load("gdn", f"vwbb_rbxfile_vwbb0.5_cap{c}"))
        if a[0] and a[1]:
            arms[f"cap {c}"] = a
    a = (load("gdn", "vwbb_rbxfile_p1cad_cap2048_tf"), load("gdn", "vwbb_rbxfile_p1cad_cap2048"))
    if a[0] and a[1]:
        arms["all + CAD 0.25"] = a
    out.append("## GDN, RepoBench rbxfile (344), change vs plain\n")
    rb_rows(out, gpt, gp, arms, cached)
    dp, dpt = load("deltanet", "vwbb_rbxfile_plain"), load("deltanet", "vwbb_rbxfile_plain_tf")
    comp = lambda A, B: {i: (B[i] if md5h(i) == 0 else A[i]) for i in set(A) & set(B)}
    darms = {}
    for lab, sfx in (("cap 256", ""), ("cap 2048", "_cap2048")):
        parts = [load("deltanet", f"vwbb_rbxfile_vwbb0.5_{pk}{sfx}{tf}") for pk in ("pickA", "pickB") for tf in ("_tf", "")]
        if all(parts):
            darms[lab] = (comp(parts[0], parts[2]), comp(parts[1], parts[3]))
    out.append("## DeltaNet, RepoBench rbxfile (344), change vs plain\n")
    if dp and darms:
        rb_rows(out, dpt, dp, darms, cached)
    pp = rows(os.path.join(R, "bench_fix", "gdn_vwbb_plainpath.jsonl"))
    c256 = rows(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5.jsonl"))
    c2048 = rows(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5_cap2048.jsonl"))
    out.append("## GDN, CrossCodeEval (1857), change vs same-path plain\n")
    if pp and c2048:
        tf = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
        ids = [i for i in c2048 if i in pp and i in c256 and i in tf and tf[i].get("name")]
        out.append("| bucket | n | metric | plain | cap 256 | cap 2048 | 2048 − 256 |\n|---|---|---|---|---|---|---|")
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
            for mname, f in (("first-id", lambda r, i: first(r[i]["pred"], tf[i]["name"])), ("ES", lambda r, i: r[i]["es"])):
                out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(pp, i) for i in s) / len(s):.1f} | {ci([f(c256, i) - f(pp, i) for i in s])} | "
                           f"{ci([f(c2048, i) - f(pp, i) for i in s])} | {ci([f(c2048, i) - f(c256, i) for i in s])} |")
        out.append("")
    # DeltaNet CCEval: fold-clean composite (Sol halves, md5 outside the 363) at caps 256 and 2048
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    hv = lambda i: halves.get(i, md5h(i))
    dpp = rows(os.path.join(R, "bench_fix", "deltanet_vwbb_plainpath.jsonl"))
    caps = {}
    for lab, sfx in (("cap 256", ""), ("cap 2048", "_cap2048")):
        A = rows(os.path.join(R, "bench_fix", f"deltanet_vwbb_vwbb0.5_pickA{sfx}.jsonl"))
        B = rows(os.path.join(R, "bench_fix", f"deltanet_vwbb_vwbb0.5_pickB{sfx}.jsonl"))
        if A and B:
            caps[lab] = {i: (B[i] if hv(i) == 0 else A[i]) for i in set(A) & set(B)}
    out.append("## DeltaNet, CrossCodeEval (1857), fold-clean layers, change vs same-path plain\n")
    if dpp and len(caps) == 2:
        tf = rows(os.path.join(R, "bench", "deltanet_cceval_ctx_full.jsonl"))
        ids = [i for i in dpp if i in tf and tf[i].get("name") and all(i in v for v in caps.values())]
        out.append("| bucket | n | metric | plain | cap 256 | cap 2048 | 2048 − 256 |\n|---|---|---|---|---|---|---|")
        a, b = caps["cap 256"], caps["cap 2048"]
        for bk in ("ctx", "infile", "absent", "all"):
            s_ = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
            for mname, f in (("first-id", lambda r, i: first(r[i]["pred"], tf[i]["name"])), ("ES", lambda r, i: r[i]["es"])):
                out.append(f"| {bk} | {len(s_)} | {mname} | {sum(f(dpp, i) for i in s_) / len(s_):.1f} | {ci([f(a, i) - f(dpp, i) for i in s_])} | "
                           f"{ci([f(b, i) - f(dpp, i) for i in s_])} | {ci([f(b, i) - f(a, i) for i in s_])} |")
        out.append("")
    else:
        out.append("not finished\n")
    # wall time and memory
    out.append("## Wall time and device memory per job\n")
    out.append("| job | wall time (s) | items | s / item | rank-0 memory |\n|---|---|---|---|---|")
    ql = os.path.join(R, "logs", "queue_map13.log")
    for f in sorted(glob.glob(os.path.join(R, "logs", "*.log"))):
        txt = open(f, errors="ignore").read()
        m = re.search(r"wrote (\d+) rows to \S+?(gdn|deltanet)_vwbb_(\S+?)\.jsonl", txt)
        if not m or not ("cap" in m.group(3) or m.group(3) in ("rbxfile_vwbb0.5", "rbxfile_vwbb0.5_tf", "vwbb0.5")):
            continue
        times = re.findall(r"\] (\d+)/(\d+) (\d+)s", txt)
        mem = re.findall(r"memory (\{.*\})", txt)
        n = int(m.group(1)); t = int(times[-1][2]) if times else None
        out.append(f"| {m.group(2)} {m.group(3)} | {t if t is not None else '–'} (rank 0) | {n} | "
                   f"{(t / max(1, int(times[-1][1]))) if times else float('nan'):.2f} | {mem[-1] if mem else '–'} |")
    p = os.path.join(R, "cachecap.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
