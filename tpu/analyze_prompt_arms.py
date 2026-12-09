"""Prompt-level arms on the fix scoreboard, from existing tf_eval outputs (no new runs). CCEval Python, the 1857 items with
a cross-file block; each model vs its own plain run (the official prompt), paired bootstrap 95% CI.
  repeat      : the identifier list of the cross-file block inserted as a comment line right before the call line (B1)
  repeat_filt : the same list filtered (B1 repeat_filt)
  near        : the block moved next to the in-file code (teacher-forced only)
  trim        : control for repeat: the same in-file tokens removed, no line inserted (GDN and T only)
Generation rows (first-id, ES) come from *_repeatgen / *_repeatfiltgen / *_trimgen; teacher-forced prefix from
*_repeat / *_repeatfilt / *_near and the generation files' prefix field. Gated repeat_filt (two-fold, readout and
top-1 gates) is in fix.md and is quoted in experiments/fix_scoreboard.md, not recomputed.
  python tpu/analyze_prompt_arms.py   ->  $RESULTS/prompt_arms.md
"""
import json
import os

from analyze_fix import R, bucket, first, rows
from analyze_scoreboard import ci3, fmt

MODELS = {"transformer": "m-a-p T", "gdn": "m-a-p GDN", "deltanet": "m-a-p DN", "gla": "m-a-p GLA",
          "fh_transformer_1.3b": "fla-hub T 1.3B", "fh_deltanet_1.3b": "fla-hub DN 1.3B", "fh_gla_1.3b": "fla-hub GLA 1.3B"}
ARMS = {"repeat": ("_repeatgen", "_repeat"), "repeat_filt": ("_repeatfiltgen", "_repeatfilt"),
        "near": (None, "_near"), "trim": ("_trimgen", None)}


def raw(t, sfx):
    p = os.path.join(R, "bench", f"{t}_cceval_ctx{sfx}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def main():
    block = set(rows(os.path.join(R, "bench_fix", "gdn_vwbb_plainpath.jsonl")))
    out = ["# Prompt-level arms (CCEval Python, 1857 items with a block; change vs the same model's plain prompt)\n",
           "| model | arm | plain xfile first-id | xfile first-id | xfile prefix (TF) | all ES | infile ES | absent ES | pass |",
           "|---|---|---|---|---|---|---|---|---|"]
    res = []
    for t, nm in MODELS.items():
        pl = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        if not pl:
            continue
        ids = [i for i in pl if i in block and pl[i].get("name") and "es" in pl[i]]
        for arm, (g_sfx, t_sfx) in ARMS.items():
            g = rows(os.path.join(R, "bench", f"{t}_cceval_ctx{g_sfx}.jsonl")) if g_sfx else {}
            tf = raw(t, t_sfx) if t_sfx else {}
            if not g and not tf:
                continue
            row = {"model": t, "arm": arm}
            xs = [i for i in ids if bucket(pl[i]) == "ctx"]
            cells = []
            if g:
                gi = [i for i in ids if i in g]
                xg = [i for i in xs if i in g]
                row["plain"] = sum(first(pl[i]["pred"], pl[i]["name"]) for i in xg) / len(xg)
                row["ctx_first"] = ci3([first(g[i]["pred"], pl[i]["name"]) - first(pl[i]["pred"], pl[i]["name"]) for i in xg])
                for bk in ("all", "infile", "absent"):
                    s = [i for i in gi if bk == "all" or bucket(pl[i]) == bk]
                    row[f"{bk}_es"] = ci3([g[i]["es"] - pl[i]["es"] for i in s])
            if tf:
                xt = [i for i in xs if i in tf]
                row["ctx_prefix"] = ci3([100.0 * (tf[i]["prefix"] - pl[i]["prefix"]) for i in xt])
            if "ctx_first" in row:
                row["pass"] = row["ctx_first"][1] > 0 and row["all_es"][2] >= 0
            res.append(row)
            out.append(f"| {nm} | {arm} | {row['plain']:.1f} | " if "plain" in row else f"| {nm} | {arm} | – | ")
            out[-1] += (f"{fmt(row.get('ctx_first'))} | {fmt(row.get('ctx_prefix'))} | {fmt(row.get('all_es'))} | "
                        f"{fmt(row.get('infile_es'))} | {fmt(row.get('absent_es'))} | "
                        f"{('PASS' if row['pass'] else 'fail') if 'pass' in row else '–'} |")
    out.append("\nRepoBench: no prompt-level arm has been run (all prompt-level runs are CCEval only).")
    open(os.path.join(R, "prompt_arms.md"), "w").write("\n".join(out) + "\n")
    json.dump(res, open(os.path.join(R, "prompt_arms.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
