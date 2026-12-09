"""Fix scoreboard from existing per-item outputs (no new runs): models x benchmarks x {cache read-out, CAD, combo}.

Models: m-a-p GDN, DN, GLA 1.3B; fla-hub DN 1.3B, GLA 1.3B. Benchmarks: CCEval Python (1857 items with a cross-file
block; buckets xfile/infile/absent), RepoBench rbxfile (344 cross-file-only) and rbimport (1147, harm only).
Arms, all two-fold / fold-clean as already run:
  read-out = vwbb, tau 0.5, readout-share head budget, first identifier only, uncapped cache where it exists (cap 2048);
             layers: GDN {10,17,18,20,21}; DN Sol pickA/pickB fold-clean (Sol halves, md5 outside the 363); GLA pickA /
             pickB fold-clean (cap 256, the only GLA run); fla-hub DN retention picks, md5 halves, other-half pick.
  CAD      = name-only CAD, alpha by two-fold (devpick/testpick files).
  combo    = refresh + name-only CAD, two-fold.
Baseline: same-code-path plain (fix_eval, tau 2) where it exists, else tf_eval plain (marked). Pass = xfile first-id
gain with CI lower bound > 0 AND all-item ES CI upper bound >= 0. Paired bootstrap 95% CI (2000 resamples, seed 0).
  python tpu/analyze_scoreboard.py   ->  $RESULTS/fix_scoreboard.md, fix_scoreboard.json
"""
import hashlib
import json
import os
import random

import bench_metrics as BM
from analyze_fix import R, bucket, first, rows

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2


def ci3(d, n=2000, seed=0):
    d = sorted(d)   # order-independent: callers build item lists from sets (hash-randomized order)
    rng = random.Random(seed)
    v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), v[int(0.025 * n)], v[int(0.975 * n) - 1]


def fmt(c):
    return "–" if c is None else f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"


def raw(name, bench="cceval"):
    p = os.path.join(R, "bench_fix", f"{name}.jsonl")
    if not os.path.exists(p):
        return {}
    d = {r["id"]: r for r in map(json.loads, open(p))}
    if bench == "repobench" and not name.endswith("_tf"):
        BM.score_rows(d, "repobench")
    return d


def fx(name):
    return rows(os.path.join(R, "bench_fix", f"{name}.jsonl"))


def merge(*names):
    d = {}
    for n in names:
        d.update(fx(n))
    return d


def comp(a, b, half):
    """items of half 0 use run b (picked on half 1), half 1 use run a."""
    return {i: (b[i] if half(i) == 0 else a[i]) for i in set(a) & set(b)} if a and b else {}


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    sol = lambda i: halves.get(i, md5(i))
    cc = {}
    # ---- CCEval arms
    cc["gdn"] = {"plain": fx("gdn_vwbb_plainpath"), "base": "same-path",
                 "read-out": fx("gdn_vwbb_vwbb0.5_cap2048"),
                 "CAD": merge("gdn_cad_devpick", "gdn_cad_testpick"), "combo": merge("gdn_combo_devpick", "gdn_combo_testpick")}
    cc["deltanet"] = {"plain": fx("deltanet_vwbb_plainpath"), "base": "same-path",
                      "read-out": comp(fx("deltanet_vwbb_vwbb0.5_pickA_cap2048"), fx("deltanet_vwbb_vwbb0.5_pickB_cap2048"), sol),
                      "CAD": merge("deltanet_cad_devpick", "deltanet_cad_testpick"),
                      "combo": merge("deltanet_combo_devpick", "deltanet_combo_testpick")}
    cc["gla"] = {"plain": rows(os.path.join(R, "bench", "gla_cceval_ctx_full.jsonl")), "base": "tf_eval",
                 "read-out": comp(fx("gla_vwbb_vwbb0.5"), fx("gla_vwbb_vwbb0.5_pickB"), sol),
                 "read-out note": "cap 256 (no uncapped GLA run)",
                 "CAD": merge("gla_cad_devpick", "gla_cad_testpick"), "combo": merge("gla_combo_devpick", "gla_combo_testpick")}
    cc["fh_deltanet_1.3b"] = {"plain": fx("fh_deltanet_1.3b_vwbb_plainpath"), "base": "same-path",
                              "read-out": comp(fx("fh_deltanet_1.3b_vwbb_retpick_h0"), fx("fh_deltanet_1.3b_vwbb_retpick_h1"), md5),
                              "CAD": {}, "combo": {}}
    cc["fh_gla_1.3b"] = {"plain": rows(os.path.join(R, "bench", "fh_gla_1.3b_cceval_ctx_full.jsonl")), "base": "tf_eval",
                         "read-out": {}, "CAD": {}, "combo": {}}
    ref = {t: rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl")) for t in cc}
    ARMS = ("read-out", "CAD", "combo")
    block = set(cc["gdn"]["plain"])   # the 1857 items with a cross-file block
    res = []
    for t, d in cc.items():
        tf = ref[t]
        ids = [i for i in d["plain"] if i in block and i in tf and tf[i].get("name") and "es" in tf[i]]
        for arm in ARMS:
            r = d[arm]
            row = {"model": t, "bench": "CCEval", "arm": arm, "base": d["base"], "note": d.get(f"{arm} note", "")}
            s_ids = [i for i in ids if i in r]
            if not r or len(s_ids) < len(ids):
                row["exists"] = False; res.append(row); continue
            row["exists"] = True
            for bk in ("ctx", "infile", "absent", "all"):
                s = [i for i in s_ids if bk == "all" or bucket(tf[i]) == bk]
                row[f"n_{bk}"] = len(s)
                row[f"{bk}_first"] = ci3([first(r[i]["pred"], tf[i]["name"]) - first(d["plain"][i]["pred"], tf[i]["name"]) for i in s])
                row[f"{bk}_es"] = ci3([r[i]["es"] - d["plain"][i]["es"] for i in s])
                if bk == "ctx":
                    row["plain_ctx_first"] = sum(first(d["plain"][i]["pred"], tf[i]["name"]) for i in s) / len(s)
            res.append(row)
    # ---- RepoBench rbxfile (gen + teacher-forced) and rbimport
    rb = {
        "gdn": {"plain": ("gdn_vwbb_rbxfile_plain", "gdn_vwbb_rbxfile_plain_tf"),
                "read-out": ("gdn_vwbb_rbxfile_vwbb0.5_cap2048", "gdn_vwbb_rbxfile_vwbb0.5_cap2048_tf"),
                "CAD": ("gdn_vwbb_rbxfile_cad", "gdn_vwbb_rbxfile_cad_tf"), "combo": ("gdn_combo_rbxfile_combo", None)},
        "deltanet": {"plain": ("deltanet_vwbb_rbxfile_plain", "deltanet_vwbb_rbxfile_plain_tf"),
                     "read-out": ("composite", None), "CAD": (None, None), "combo": (None, None)},
    }
    for t in ("gdn", "deltanet", "gla", "fh_deltanet_1.3b", "fh_gla_1.3b"):
        d = rb.get(t)
        for arm in ARMS:
            row = {"model": t, "bench": "RB xfile", "arm": arm, "base": "same-path", "note": ""}
            if not d or d[arm][0] is None:
                row["exists"] = False; res.append(row); continue
            pg, pt = raw(d["plain"][0], "repobench"), raw(d["plain"][1], "repobench")
            if d[arm][0] == "composite":
                g = comp(raw("deltanet_vwbb_rbxfile_vwbb0.5_pickA_cap2048", "repobench"), raw("deltanet_vwbb_rbxfile_vwbb0.5_pickB_cap2048", "repobench"), md5)
                tt = comp(raw("deltanet_vwbb_rbxfile_vwbb0.5_pickA_cap2048_tf", "repobench"), raw("deltanet_vwbb_rbxfile_vwbb0.5_pickB_cap2048_tf", "repobench"), md5)
            else:
                g = raw(d[arm][0], "repobench")
                tt = raw(d[arm][1], "repobench") if d[arm][1] else {}
            if arm == "combo":
                row["note"] = "generation only"
            row["exists"] = bool(g)
            ids = [i for i in pg if i in g]
            row["n_ctx"] = len(ids)
            row["plain_ctx_first"] = sum(first(pg[i]["pred"], pg[i]["name"]) for i in ids) / len(ids)
            row["ctx_first"] = ci3([first(g[i]["pred"], pg[i]["name"]) - first(pg[i]["pred"], pg[i]["name"]) for i in ids])
            row["all_es"] = ci3([g[i]["es"] - pg[i]["es"] for i in ids])
            if tt:
                ti = [i for i in pt if i in tt]
                row["ctx_prefix"] = ci3([100.0 * (tt[i]["prefix"] - pt[i]["prefix"]) for i in ti])
            res.append(row)
    for t in ("gdn", "deltanet", "gla", "fh_deltanet_1.3b", "fh_gla_1.3b"):
        row = {"model": t, "bench": "RB import (harm)", "arm": "read-out", "base": "same-path", "note": "cap 256"}
        pg, g = raw(f"{t}_vwbb_rbimport_plain", "repobench"), raw(f"{t}_vwbb_rbimport_vwbb0.5", "repobench")
        pt, tt = raw(f"{t}_vwbb_rbimport_plain_tf"), raw(f"{t}_vwbb_rbimport_vwbb0.5_tf")
        row["exists"] = bool(pg and g)
        if row["exists"]:
            ids = [i for i in pg if i in g]
            row["n_all"] = len(ids)
            row["all_first"] = ci3([first(g[i]["pred"], pg[i]["name"]) - first(pg[i]["pred"], pg[i]["name"]) for i in ids])
            row["all_es"] = ci3([g[i]["es"] - pg[i]["es"] for i in ids])
            ti = [i for i in pt if i in tt]
            if ti:
                row["all_prefix"] = ci3([100.0 * (tt[i]["prefix"] - pt[i]["prefix"]) for i in ti])
        res.append(row)
    for row in res:
        if row["exists"] and "ctx_first" in row:
            row["pass"] = row["ctx_first"][1] > 0 and row["all_es"][2] >= 0
    json.dump(res, open(os.path.join(R, "fix_scoreboard.json"), "w"), indent=1)
    names = {"gdn": "m-a-p GDN", "deltanet": "m-a-p DN", "gla": "m-a-p GLA", "fh_deltanet_1.3b": "fla-hub DN 1.3B", "fh_gla_1.3b": "fla-hub GLA 1.3B"}
    out = ["# Fix scoreboard (existing runs only; change vs the same model without fix)\n",
           "| model | benchmark | arm | plain xfile first-id | xfile first-id | xfile prefix (TF) | all ES | infile ES | absent ES | pass | baseline / note |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in res:
        if row["bench"] == "RB import (harm)":
            continue
        if not row["exists"]:
            out.append(f"| {names[row['model']]} | {row['bench']} | {row['arm']} | – | not run | – | – | – | – | – | |"); continue
        out.append(f"| {names[row['model']]} | {row['bench']} | {row['arm']} | {row['plain_ctx_first']:.1f} | {fmt(row.get('ctx_first'))} | "
                   f"{fmt(row.get('ctx_prefix'))} | {fmt(row.get('all_es'))} | {fmt(row.get('infile_es'))} | {fmt(row.get('absent_es'))} | "
                   f"{'PASS' if row['pass'] else 'fail'} | {row['base']}{'; ' + row['note'] if row['note'] else ''} |")
    out += ["", "RepoBench import-only (1147, harm check; name reachable in-file via the import):", "",
            "| model | arm | first-id | prefix (TF) | ES |", "|---|---|---|---|---|"]
    for row in res:
        if row["bench"] == "RB import (harm)":
            out.append(f"| {names[row['model']]} | read-out | " + (f"{fmt(row['all_first'])} | {fmt(row.get('all_prefix'))} | {fmt(row['all_es'])} |" if row["exists"] else "not run | – | – |"))
    open(os.path.join(R, "fix_scoreboard.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
