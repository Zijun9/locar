"""Read-out on a GDN hybrid: pick 5 of its linear (GDN) layers by the right-minus-wrong readout share of retention
attribution on each md5 half (items of half h use the other half's pick), write the picks and queue same-path plain
plus the read-out with each pick (uncapped cache, GDN settings).   python tpu/hybrid_pick.py --tag gdn_h24
"""
import argparse
import hashlib
import json
import os

import torch

from analyze_fix import R

MODELS = {"gdn_h24": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-24-1", "gdn_h12": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gdn_h24")
    a = ap.parse_args()
    md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    res = torch.load(os.path.join(R, "retention", f"{a.tag}.pt"), weights_only=False)
    lab = {}
    for l in open(os.path.join(R, "bench", f"{a.tag}_cceval_ctx_full.jsonl")):
        r = json.loads(l)
        if r.get("prefix") is not None:
            lab[r["id"]] = int(not r["prefix"])
    res = [x for x in res if x["id"] in lab]
    picks = {}
    for h in (0, 1):
        sub = [x for x in res if md5(x["id"]) == h]
        share = torch.stack([torch.stack([L["share"] for L in x["layers"]]).max(-1).values for x in sub])
        y = torch.tensor([lab[x["id"]] for x in sub]).bool()
        picks[h] = sorted(torch.topk(share[~y].mean(0) - share[y].mean(0), 5).indices.tolist())   # linear-layer ordinals
    json.dump({"picks": picks}, open(os.path.join(R, f"{a.tag}_picks.json"), "w"))
    X = "--xla_cache /dev/shm/cs239s20/xla_cache"
    F = (f"python tpu/fix_eval.py --model {MODELS[a.tag]} --tag {a.tag} --mode vwbb --tau 0.5 --m 64 --max_cache 2048 "
         f"--only_ids results_tpu/p1cad_ids/sol1857.txt")
    j = lambda s: ",".join(map(str, s))
    lines = [f"# read-out on the {a.tag} hybrid: layers (linear-layer ordinals) from retention on md5 halves",
             f"{F} --layers {j(picks[0])} --tau 2.0 --suffix _plainpath {X}",
             f"{F} --layers {j(picks[0])} --suffix _retpick_h0 {X}", f"{F} --layers {j(picks[1])} --suffix _retpick_h1 {X}"]
    q = os.path.join(os.path.dirname(R), "tpu", "queues", "map13.txt")
    L = open(q).read().split("\n")
    while L and not L[-1].strip():
        L.pop()
    if not any(f"--tag {a.tag} --mode vwbb" in l for l in L):
        L += lines
        open(q + ".tmp", "w").write("\n".join(L) + "\n")
        os.replace(q + ".tmp", q)
    print(a.tag, "picks", picks)


if __name__ == "__main__":
    main()
