"""GDN P1 (vwbb, tau 0.5) on RepoBench Python, cross_file_first 2k+4k (fix_eval --bench rbxfile / rbimport).
rbxfile = Sol's cross-file-only targets (n = 344, rb_xfile.py / rb_fix.py); rbimport = secondary set (target named in the
in-file part only on import lines). Prompt = official prompt + gold line prefix, so the first generated identifier is the
target. Plain = the same code path with tau 2 (the gate never fires).
Teacher-forced prefix / full (as rb_fix.py) and generation first-id / ES (ES on the rest of the line from the target),
change vs plain with paired bootstrap 95% CIs. Sol references (rbfix, same 344, teacher-forced prefix): T 61.6,
GDN plain 49.1, GDN combo 61.6.
  python tpu/analyze_rb_p1.py   ->  $RESULTS/p1_repobench_gdn.md
"""
import json
import os

import bench_metrics as BM
from analyze_fix import R, ci, first


def load(name):
    p = os.path.join(R, "bench_fix", f"gdn_vwbb_{name}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def main():
    out = ["# GDN P1 (vwbb, tau 0.5) on RepoBench Python (cross_file_first, 2k+4k)\n",
           "Sol references on rbxfile (teacher-forced prefix): Transformer 61.6, GDN plain 49.1, GDN combo 61.6.\n"]
    for bench in ("rbxfile", "rbimport"):
        tf_p, tf_f = load(f"{bench}_plain_tf"), load(f"{bench}_vwbb0.5_tf")
        g_p, g_f = load(f"{bench}_plain"), load(f"{bench}_vwbb0.5")
        out.append(f"## {bench}{' (secondary set)' if bench == 'rbimport' else ' (Sol cross-file-only)'}\n")
        out.append("| metric | n | plain | vwbb0.5 | change [95% CI] |\n|---|---|---|---|---|")
        if tf_p and tf_f:
            ids = [i for i in tf_p if i in tf_f]
            for k in ("prefix", "full"):
                a = [100.0 * tf_p[i][k] for i in ids]; b = [100.0 * tf_f[i][k] for i in ids]
                out.append(f"| teacher-forced {k} | {len(ids)} | {sum(a) / len(a):.1f} | {sum(b) / len(b):.1f} | "
                           f"{ci([y - x for x, y in zip(a, b)])} |")
        if g_p and g_f:
            BM.score_rows(g_p, "repobench"); BM.score_rows(g_f, "repobench")
            ids = [i for i in g_p if i in g_f]
            for k, f in (("generation first-id", lambda r, i: first(r[i]["pred"], r[i]["name"])),
                         ("generation ES (rest of line)", lambda r, i: r[i]["es"]),
                         ("generation EM (rest of line)", lambda r, i: 100.0 * r[i]["em"])):
                a = [f(g_p, i) for i in ids]; b = [f(g_f, i) for i in ids]
                out.append(f"| {k} | {len(ids)} | {sum(a) / len(a):.1f} | {sum(b) / len(b):.1f} | "
                           f"{ci([y - x for x, y in zip(a, b)])} |")
        if not (tf_p and tf_f) and not (g_p and g_f):
            out.append("| not finished | | | | |")
        out.append("")
    p = os.path.join(R, "p1_repobench_gdn.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
