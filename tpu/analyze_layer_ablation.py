"""Layer ablation of the cache read-out (GDN, CCEval, 1857 items with a cross-file block, uncapped cache, same total
budget 64 x 5 x heads) and the check of the retention-based layer-pick rule on the m-a-p models.
Arms: the restore set {10,17,18,20,21}; each restore layer alone; 10 seeded random 5-layer sets; the 5 layers with the
lowest gold-free readout share (gate file). Rule check: layers picked by the right-minus-wrong readout share of retention
attribution on one Sol half, used on the other half (GDN: {17,18,20,21,22} picked on A, {10,17,18,20,22} on B;
DeltaNet: {16,...,20} on both). Change vs the same-path plain, and vs the restore set, paired 95% CI.
  python tpu/analyze_layer_ablation.py   ->  $RESULTS/layer_ablation.md
"""
import hashlib
import json
import os
import statistics as st

from analyze_fix import R, bucket, ci, first, rows


def main():
    sets = json.load(open(os.path.join(R, "layer_ablation_sets.json")))
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    hv = lambda i: halves.get(i, int(hashlib.md5(i.encode()).hexdigest(), 16) % 2)
    load = lambda t, s: rows(os.path.join(R, "bench_fix", f"{t}_vwbb_{s}.jsonl"))
    tf = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
    pp, full = load("gdn", "plainpath"), load("gdn", "vwbb0.5_cap2048")
    arms = {f"layer {l} alone": load("gdn", f"abl_single{l}") for l in sets["full"]}
    arms.update({f"random {k}: {s}": load("gdn", f"abl_rand{k}") for k, s in enumerate(sets["random"])})
    arms[f"lowest readout share {sets['low_share']}"] = load("gdn", "abl_lowshare")
    ra, rb = load("gdn", "retpick_A"), load("gdn", "retpick_B")
    if ra and rb:
        arms["retention pick (fold-clean)"] = {i: (rb[i] if hv(i) == 0 else ra[i]) for i in set(ra) & set(rb)}
    arms = {k: v for k, v in arms.items() if v}
    ids = [i for i in full if i in pp and i in tf and tf[i].get("name") and all(i in v for v in arms.values())]
    fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
    es = lambda r, i: r[i]["es"]
    xf = [i for i in ids if bucket(tf[i]) == "ctx"]
    out = ["# Layer ablation of the cache read-out (GDN, CCEval Python, uncapped cache)\n",
           f"n = {len(ids)} (xfile {len(xf)}); same total budget; change vs same-path plain and vs the restore set {sets['full']}.\n",
           "| arm | xfile first-id vs plain | xfile first-id vs restore set | xfile ES vs plain | all-items ES vs plain |\n|---|---|---|---|---|",
           f"| restore set {sets['full']} | {ci([fi(full, i) - fi(pp, i) for i in xf])} | – | {ci([es(full, i) - es(pp, i) for i in xf])} | {ci([es(full, i) - es(pp, i) for i in ids])} |"]
    rnd = []
    for k, v in arms.items():
        d = sum(fi(v, i) - fi(pp, i) for i in xf) / len(xf)
        if k.startswith("random"):
            rnd.append(d)
        out.append(f"| {k} | {ci([fi(v, i) - fi(pp, i) for i in xf])} | {ci([fi(v, i) - fi(full, i) for i in xf])} | "
                   f"{ci([es(v, i) - es(pp, i) for i in xf])} | {ci([es(v, i) - es(pp, i) for i in ids])} |")
    if rnd:
        fd = sum(fi(full, i) - fi(pp, i) for i in xf) / len(xf)
        out.append(f"\nRandom 5-layer sets ({len(rnd)}): xfile first-id gain min {min(rnd):+.1f}, median {st.median(rnd):+.1f}, "
                   f"max {max(rnd):+.1f}; restore set {fd:+.1f}, above {sum(r < fd for r in rnd)}/{len(rnd)}.\n")
    # DeltaNet rule check
    dpp = load("deltanet", "plainpath"); dret = load("deltanet", "retpick_AB")
    A, B = load("deltanet", "vwbb0.5_pickA_cap2048"), load("deltanet", "vwbb0.5_pickB_cap2048")
    dtf = rows(os.path.join(R, "bench", "deltanet_cceval_ctx_full.jsonl"))
    if dpp and dret and A and B:
        dfull = {i: (B[i] if hv(i) == 0 else A[i]) for i in set(A) & set(B)}
        ids = [i for i in dpp if i in dret and i in dfull and i in dtf and dtf[i].get("name")]
        xf = [i for i in ids if bucket(dtf[i]) == "ctx"]
        f2 = lambda r, i: first(r[i]["pred"], dtf[i]["name"])
        out.append("## DeltaNet rule check (uncapped cache)\n")
        out.append("| arm | xfile first-id vs plain | vs restore sets | all-items ES vs plain |\n|---|---|---|---|")
        out.append(f"| restore sets (fold-clean) | {ci([f2(dfull, i) - f2(dpp, i) for i in xf])} | – | {ci([es(dfull, i) - es(dpp, i) for i in ids])} |")
        out.append(f"| retention pick {{16..20}} | {ci([f2(dret, i) - f2(dpp, i) for i in xf])} | {ci([f2(dret, i) - f2(dfull, i) for i in xf])} | "
                   f"{ci([es(dret, i) - es(dpp, i) for i in ids])} |")
    p = os.path.join(R, "layer_ablation.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
