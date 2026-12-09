"""Apply the pre-registered criterion for the retention-based layer rule (written down on 2026-11-09 before the runs; see experiments/cache_readout.md) and, if
it allows, queue the fla-hub DeltaNet 1.3B read-out runs.

Criterion, per m-a-p model (GDN, DeltaNet), CCEval xfile items, uncapped cache, same-path plain:
  (a) the retention-picked read-out has a CI-clear xfile first-id gain over plain;
  (b) its paired difference from the restore-set read-out has a 95% CI that includes 0 or is positive.
Pass for both -> run fla-hub DN 1.3B. Pass for GDN only -> run it, labelled "layer rule not validated on DeltaNet".
Fail for both -> stop.

fla-hub DN 1.3B layers: top 5 by right-minus-wrong mean max-head readout share in its retention file, picked on each md5
half of its xfile items and used on the other half (no Sol picks exist for this model).
Writes $RESULTS/flahub_gate.md and appends jobs to tpu/queues/map13.txt when allowed.
  python tpu/flahub_gate.py
"""
import hashlib
import json
import os
import random

import torch

from analyze_fix import R, bucket, first, rows


def boot(d, n=2000, seed=0):
    rng = random.Random(seed)
    v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), v[int(0.025 * n)], v[int(0.975 * n) - 1]


def check(tag, ret, full, pp, tf):
    ids = [i for i in pp if i in ret and i in full and i in tf and tf[i].get("name") and bucket(tf[i]) == "ctx"]
    fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
    g = boot([fi(ret, i) - fi(pp, i) for i in ids])
    d = boot([fi(ret, i) - fi(full, i) for i in ids])
    ok = g[1] > 0 and d[2] >= 0
    return ok, f"| {tag} | {len(ids)} | {g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}] | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] | {'pass' if ok else 'fail'} |"


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    hv = lambda i: halves.get(i, md5(i))
    load = lambda t, s: rows(os.path.join(R, "bench_fix", f"{t}_vwbb_{s}.jsonl"))
    out = ["# Retention-based layer rule: pre-registered check and fla-hub DeltaNet decision\n",
           "| model | xfile n | retention pick vs plain (first-id) | retention pick − restore set | result |\n|---|---|---|---|---|"]
    gtf = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
    ra, rb = load("gdn", "retpick_A"), load("gdn", "retpick_B")
    gret = {i: (rb[i] if hv(i) == 0 else ra[i]) for i in set(ra) & set(rb)}
    ok_g, line = check("GDN", gret, load("gdn", "vwbb0.5_cap2048"), load("gdn", "plainpath"), gtf)
    out.append(line)
    dtf = rows(os.path.join(R, "bench", "deltanet_cceval_ctx_full.jsonl"))
    A, B = load("deltanet", "vwbb0.5_pickA_cap2048"), load("deltanet", "vwbb0.5_pickB_cap2048")
    dfull = {i: (B[i] if hv(i) == 0 else A[i]) for i in set(A) & set(B)}
    ok_d, line = check("DeltaNet", load("deltanet", "retpick_AB"), dfull, load("deltanet", "plainpath"), dtf)
    out.append(line)
    if ok_g and ok_d:
        decision, label = "pass for both: run fla-hub DeltaNet 1.3B", ""
    elif ok_g:
        decision, label = "pass for GDN only: run fla-hub DeltaNet 1.3B, labelled as using a layer rule not validated on DeltaNet", "unvalidated"
    else:
        decision, label = "fail: stop and report (no fla-hub runs)", None
    out.append(f"\nDecision: {decision}.\n")
    if label is not None:
        tag = "fh_deltanet_1.3b"
        res = torch.load(os.path.join(R, "retention", f"{tag}.pt"), weights_only=False)
        lab = {}
        for l in open(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl")):
            r = json.loads(l)
            if r.get("prefix") is not None:
                lab[r["id"]] = int(not r["prefix"])
        res = [x for x in res if x["id"] in lab]
        picks = {}
        for h in (0, 1):
            sub = [x for x in res if md5(x["id"]) == h]
            share = torch.stack([torch.stack([L["share"] for L in x["layers"]]).max(-1).values for x in sub])
            y = torch.tensor([lab[x["id"]] for x in sub]).bool()
            gap = share[~y].mean(0) - share[y].mean(0)
            picks[h] = sorted(torch.topk(gap, 5).indices.tolist())
        out.append(f"fla-hub DeltaNet 1.3B picks (md5 halves): half 0 {picks[0]}, half 1 {picks[1]}; items of half h use the "
                   f"other half's pick.\n")
        X = "--xla_cache /dev/shm/cs239s20/xla_cache"
        F = (f"python tpu/fix_eval.py --model fla-hub/delta_net-1.3B-100B --tag {tag} --mode vwbb --tau 0.5 --m 64 "
             f"--max_cache 2048 --only_ids results_tpu/p1cad_ids/sol1857.txt")
        j = lambda s: ",".join(map(str, s))
        lines = [f"# fla-hub DeltaNet 1.3B read-out ({decision}); layers from retention on md5 halves",
                 f"{F} --layers {j(picks[0])} --tau 2.0 --suffix _plainpath {X}",
                 f"{F} --layers {j(picks[0])} --suffix _retpick_h0 {X}",
                 f"{F} --layers {j(picks[1])} --suffix _retpick_h1 {X}"]
        q = os.path.join(os.path.dirname(R), "tpu", "queues", "map13.txt")
        L = open(q).read().split("\n")
        while L and not L[-1].strip():
            L.pop()
        if not any("fh_deltanet_1.3b --mode vwbb" in l for l in L):
            L += lines
            open(q + ".tmp", "w").write("\n".join(L) + "\n")
            os.replace(q + ".tmp", q)
        json.dump({"decision": decision, "label": label, "picks": picks}, open(os.path.join(R, "flahub_gate.json"), "w"))
    p = os.path.join(R, "flahub_gate.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
