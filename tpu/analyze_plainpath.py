"""Code-path check: plain greedy through fix_eval (vwbb with tau 2, the gate never fires) vs plain greedy through
tf_eval / static_gen (the baseline of every table), and P1 / P1+CAD / combo against the same-path plain baseline.
1857 items with a cross-file block; paired bootstrap 95% CI.   python tpu/analyze_plainpath.py -> $RESULTS/plainpath.md
"""
import glob
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    out = ["# Same-code-path plain baseline (fix_eval, tau 2) vs the tf_eval baseline, and fixes vs each\n"]
    for t, a_run, b_run in (("gdn", "vwbb_vwbb0.5", "vwbb_vwbb0.5"), ("deltanet", "vwbb_vwbb0.5_pickA", "vwbb_vwbb0.5_pickB")):
        tf = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        pp = rows(os.path.join(R, "bench_fix", f"{t}_vwbb_plainpath.jsonl"))
        if not pp:
            out.append(f"## {t}: not finished\n"); continue
        A, B = rows(os.path.join(R, "bench_fix", f"{t}_{a_run}.jsonl")), rows(os.path.join(R, "bench_fix", f"{t}_{b_run}.jsonl"))
        p1 = {i: (B[i] if halves.get(i, int(hashlib.md5(i.encode()).hexdigest(), 16) % 2) == 0 else A[i]) for i in set(A) & set(B)}
        pc = {}
        for f in glob.glob(os.path.join(R, "bench_fix", f"{t}_vwbb_p1cad_g*.jsonl")):
            pc.update(rows(f))
        combo = {}
        for sfx in ("_devpick", "_testpick"):
            combo.update(rows(os.path.join(R, "bench_fix", f"{t}_combo{sfx}.jsonl")))
        ids = [i for i in pp if i in tf and "es" in tf[i] and tf[i].get("name") and i in p1 and i in pc and i in combo]
        same = sum(pp[i]["pred"] == tf[i]["pred"] for i in ids)
        out.append(f"## {t} (n={len(ids)}; identical predictions, fix_eval plain vs tf_eval plain: {same}/{len(ids)})\n")
        fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
        es = lambda r, i: r[i]["es"]
        cols = {"fix_eval plain − tf_eval plain": (pp, tf), "P1 − same-path plain": (p1, pp),
                "P1+CAD − same-path plain": (pc, pp), "combo − same-path plain": (combo, pp)}
        out.append("| bucket | n | metric | " + " | ".join(cols) + " |\n|---|---|---|" + "---|" * len(cols))
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", es)):
                out.append(f"| {bk} | {len(s)} | {mname} | " + " | ".join(ci([f(x, i) - f(y, i) for i in s]) for x, y in cols.values()) + " |")
        out.append("")
    p = os.path.join(R, "plainpath.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
