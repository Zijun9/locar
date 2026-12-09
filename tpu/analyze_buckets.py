"""CrossCodeEval Python name copying (prefix metric) by where the name is, for one model group, and the B1 placement
variants. Buckets from the official prompt: xfile = name only in the cross-file block (2+ tokens), infile = name in the
in-file part, none = name not in the prompt. Paired bootstrap 95% CIs.
  python tpu/analyze_buckets.py [--group map|flahub]      -> $RESULTS/buckets_<group>.md
"""
import argparse
import json
import os
import random

R = os.path.join(os.environ.get("RESULTS", "results_tpu"), "bench")
GROUPS = {
    "map": [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"),
            ("gdn_h3", "GDN 3-1"), ("gdn_h6", "GDN 6-1"), ("gdn_h12", "GDN 12-1"), ("gdn_h24", "GDN 24-1")],
    "flahub": [("fh_transformer_1.3b", "T 1.3B"), ("fh_gla_1.3b", "GLA 1.3B"), ("fh_deltanet_1.3b", "DN 1.3B"),
               ("fh_transformer_2.7b", "T 2.7B"), ("fh_gla_2.7b", "GLA 2.7B"), ("fh_deltanet_2.7b", "DN 2.7B")],
}


def load(tag, sfx):
    p = os.path.join(R, f"{tag}_cceval_ctx{sfx}.jsonl")
    if not os.path.exists(p):
        return None
    return {r["id"]: r for r in map(json.loads, open(p))}


def bucket(r):
    if r.get("prefix") is None:
        return None
    if r["name_in_ctx"] and not r["name_in_infile"]:
        return "xfile" if r["name_ntok"] >= 2 else None
    if r["name_in_infile"]:
        return "infile"
    return "none"


def ci(a, b, ids, n=2000, seed=0):
    rng = random.Random(seed)
    d = [int(a[i]["prefix"]) - int(b[i]["prefix"]) for i in ids]
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return 100 * sum(d) / len(d), 100 * bs[int(0.025 * n)], 100 * bs[int(0.975 * n) - 1]


def fmt(acc, diff=None):
    return f"{acc:.1f}" if diff is None else f"{acc:.1f} ({diff[0]:+.1f} [{diff[1]:+.1f}, {diff[2]:+.1f}])"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="map", choices=list(GROUPS))
    a = ap.parse_args()
    models = GROUPS[a.group]
    ref = models[0][0] if a.group == "map" else None
    out = []
    off = {t: load(t, "_full") for t, _ in models}
    off = {t: v for t, v in off.items() if v}
    base = next(iter(off.values()))
    B = {b: [i for i, r in base.items() if bucket(r) == b] for b in ("xfile", "infile", "none")}
    out.append(f"## CrossCodeEval Python, prefix metric by bucket, official prompt (vs the group's Transformer)\n")
    out.append("| model | name only cross-file (n={}) | name in file (n={}) | name not in prompt (n={}) |".format(
        *[len(B[b]) for b in ("xfile", "infile", "none")]) + "\n|---|---|---|---|")
    for t, lab in models:
        if t not in off:
            out.append(f"| {lab} | not finished | | |"); continue
        refs = "fh_transformer_2.7b" if "2.7b" in t else ("fh_transformer_1.3b" if t.startswith("fh_") else ref)
        cells = []
        for b in ("xfile", "infile", "none"):
            ids = B[b]
            acc = 100 * sum(off[t][i]["prefix"] for i in ids) / len(ids)
            cells.append(fmt(acc, None if t == refs else ci(off[t], off[refs], ids)))
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    if a.group == "map":
        out.append("\n## B1 placement (same items; difference vs the same model's official prompt, paired 95% CI)\n")
        out.append("| model | xfile official | xfile near | xfile repeat | infile near | infile repeat | none repeat |\n"
                   "|---|---|---|---|---|---|---|")
        for t, lab in models:
            near, rep = load(t, "_near"), load(t, "_repeat")
            if t not in off or not near or not rep:
                out.append(f"| {lab} | not finished | | | | | |"); continue
            row = [fmt(100 * sum(off[t][i]["prefix"] for i in B["xfile"]) / len(B["xfile"]))]
            for v, b in ((near, "xfile"), (rep, "xfile"), (near, "infile"), (rep, "infile"), (rep, "none")):
                ids = [i for i in B[b] if i in v and v[i].get("prefix") is not None]
                acc = 100 * sum(v[i]["prefix"] for i in ids) / len(ids)
                row.append(fmt(acc, ci(v, off[t], ids)))
            out.append(f"| {lab} | " + " | ".join(row) + " |")
        out.append("\nGap to the Transformer under each layout (cross-file-only, paired 95% CI):\n")
        out.append("| model | official | near | repeat |\n|---|---|---|---|")
        Tn, Tr = load(ref, "_near"), load(ref, "_repeat")
        for t, lab in models[1:]:
            near, rep = load(t, "_near"), load(t, "_repeat")
            if t not in off or not near or not rep:
                continue
            cells = [ci(off[t], off[ref], B["xfile"]), ci(near, Tn, B["xfile"]), ci(rep, Tr, B["xfile"])]
            out.append(f"| {lab} | " + " | ".join(f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]" for c in cells) + " |")
    p = os.path.join(os.path.dirname(R), f"buckets_{a.group}.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
