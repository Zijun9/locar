"""DAG++-style gate (ICSE 2025), gold-free: from the plain greedy generation on the official prompt, take the predicted
first identifier; fire the fix if (a) that identifier does not occur in the prompt (word match), or (b) the minimum
probability over its subtokens is below tau. (b) needs per-subtoken probabilities of the predicted identifier: read from
{tag}_cceval_ctx_dagprob.jsonl if present (field minlp, from tf_eval --target_pred); otherwise only (a) is evaluated, and (a) OR
(first-subtoken top-1 log-prob < tau) is reported as a stand-in (first-subtoken top-1 >= min over subtokens).
Strict two-fold choice of tau as analyze_gate.py; fix = repeat / repeat_filt (teacher-forced prefix metric).
  python tpu/analyze_dag.py --tags gdn,deltanet,gla --variant repeatfilt
"""
import argparse
import hashlib
import json
import os
import random
import re

import tf_eval
from analyze_gate import bucket, ci, load
from analyze_retention import auroc

R = os.environ.get("RESULTS", "results_tpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="gdn,deltanet,gla")
    ap.add_argument("--variant", default="repeatfilt", choices=["repeat", "repeatfilt"])
    a = ap.parse_args()
    tf_eval.env_paths("python")
    from transformers import AutoTokenizer
    from bench_eval import word_re
    out = [f"# DAG++-style gate for {a.variant} (gold-free; strict two-fold; prefix metric, CCEval Python)\n"]
    for tag in a.tags.split(","):
        off = load(tag, "_full")
        rep = (load(tag, "_repeat") or load(tag, "_repeatgen")) if a.variant == "repeat" else load(tag, "_repeatfilt")
        t1 = load(tag, "_top1")
        mp = load(tag, "_dagprob")
        if not (off and rep):
            out.append(f"## {tag}: not finished\n"); continue
        tok = AutoTokenizer.from_pretrained("m-a-p/transformer_1.3B_baseline")
        prompts = {it["id"]: it["text"] for it in tf_eval.bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25")}
        ids = [i for i in off if bucket(off[i]) in ("xfile", "infile", "none") and i in rep and
               rep[i].get("prefix") is not None and "pred" in off[i]]
        absent, plp = {}, {}
        for i in ids:
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", off[i]["pred"])
            ident = m.group(1) if m else ""
            absent[i] = (not ident) or not word_re(ident).search(prompts[i])      # (a): never looks at the gold name
            if mp and i in mp:
                plp[i] = mp[i]["minlp"]
            elif t1 and i in t1:
                plp[i] = t1[i]["top1_lp_call"]                                     # stand-in for (b)
        src = "min over subtokens" if mp else "first-subtoken top-1 (stand-in; >= the min)"
        half = {i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in ids}
        taus = sorted(set(round(v, 3) for v in plp.values()))
        taus = [-1e9] + taus[:: max(1, len(taus) // 200)]
        rules = {"(a) only": lambda i, t: absent[i],
                 f"(a) or {src} < tau": lambda i, t: absent[i] or plp.get(i, 0.0) < t}
        f = lambda c: f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"
        out.append(f"## {tag} (n={len(ids)}; (a) fires on {100 * sum(absent.values()) / len(ids):.0f}% of items)\n")
        changed = [i for i in ids if int(rep[i]["prefix"]) != int(off[i]["prefix"])]
        helps = [int(rep[i]["prefix"]) > int(off[i]["prefix"]) for i in changed]
        out.append(f"AUROC for 'fix helps' among the {len(changed)} items where the fix changes the outcome: "
                   f"(a) {auroc([float(absent[i]) for i in changed], helps):.3f}; "
                   f"-{src} {auroc([-plp.get(i, 0.0) for i in changed], helps):.3f}\n")
        for name, rule in rules.items():
            use, picks = {}, []
            for fold in (0, 1):
                dev = [i for i in ids if half[i] == fold]
                tau = max(taus, key=lambda t: sum(int((rep if rule(i, t) else off)[i]["prefix"]) for i in dev))
                picks.append(tau)
                for i in ids:
                    if half[i] != fold:
                        use[i] = rule(i, tau)
            out.append(f"### {name} (tau per fold {picks[0]:.3f} / {picks[1]:.3f}; fix used on "
                       f"{100 * sum(use.values()) / len(use):.0f}%)\n")
            out.append("| bucket | n | official | always fix (vs official) | gated (vs official) | gated vs always |\n"
                       "|---|---|---|---|---|---|")
            for b in ("xfile", "infile", "none", "all"):
                bi = [i for i in ids if b == "all" or bucket(off[i]) == b]
                o = 100 * sum(off[i]["prefix"] for i in bi) / len(bi)
                g = {i: (rep if use[i] else off)[i]["prefix"] for i in bi}
                out.append(f"| {b} | {len(bi)} | {o:.1f} | {f(ci([int(rep[i]['prefix']) - int(off[i]['prefix']) for i in bi]))} | "
                           f"{f(ci([int(g[i]) - int(off[i]['prefix']) for i in bi]))} | "
                           f"{f(ci([int(g[i]) - int(rep[i]['prefix']) for i in bi]))} |")
            out.append("")
    p = os.path.join(R, f"gate_dag_{a.variant}.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
