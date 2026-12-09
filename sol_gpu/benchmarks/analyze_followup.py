"""Follow-ups: (1) distance buckets within location groups (ctx-only / in-file), gap vs Transformer with paired CI;
(2) CAD x/n checks; (3) CAD gain difference vs Transformer with paired CI, and a chosen on a held-out split.
Writes sol_gpu/results/benchmarks/bench_followup.md."""
import os
import json
import random

B = os.path.expanduser("~") + "/project/results/bench"
F = os.path.expanduser("~") + "/project/results/bench_fix"
M = [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3-1"),
     ("gdn_h12", "GDN hybrid 12-1")]
NV = [("nv_transformer", "Transformer 8B"), ("nv_mamba2", "Mamba-2 8B"), ("nv_hybrid", "Mamba-2-Hybrid 8B")]


def load(p):
    try:
        return {r["id"]: r for r in map(json.loads, open(p))}
    except FileNotFoundError:
        return {}


def ci(d, n=2000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(100 * sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def dist_tables(L, group):
    data = {t: (lab, load(f"{B}/{t}_cceval_ctx.jsonl")) for t, lab in group}
    data = {t: v for t, v in data.items() if v[1]}
    ref = group[0][0]; rc = data[ref][1]
    common = set.intersection(*[set(c) for _, c in data.values()])
    buckets = [("< 256", 0, 256), ("256–1023", 256, 1024), ("≥ 1024", 1024, 10 ** 9)]
    for locname, sel in (("name only in the cross-file context", lambda r: r["name_in_ctx"] and not r["name_in_infile"]),
                         ("name in the in-file prompt", lambda r: r["name_in_infile"])):
        L.append(f"**{locname}** — prefix accuracy by distance (tokens from the last earlier mention to the call); "
                 f"cells: acc, n, gap vs {data[ref][0]} [95% paired CI]\n")
        L.append("| model | " + " | ".join(b[0] for b in buckets) + " |"); L.append("|---|" + "---|" * len(buckets))
        for t, (lab, c) in data.items():
            cells = []
            for _, lo, hi in buckets:
                ids = [i for i in common if sel(rc[i]) and c[i].get("prefix") is not None and rc[i].get("prefix") is not None
                       and rc[i].get("d_last") is not None and lo <= rc[i]["d_last"] < hi]
                acc = 100 * sum(c[i]["prefix"] for i in ids) / max(1, len(ids))
                if t == ref:
                    cells.append(f"{acc:.1f} (n={len(ids)})")
                else:
                    d = [c[i]["prefix"] - rc[i]["prefix"] for i in ids]; a, b = ci(d)
                    cells.append(f"{acc:.1f} ({100*sum(d)/len(d):+.1f} [{a:+.1f}, {b:+.1f}])")
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")


def main():
    L = ["# Follow-up analyses\n", "## 1. Distance within location (CrossCodeEval, unmodified)\n",
         "Distance buckets use the Transformer's tokenizer counts for m-a-p (same tokenizer for all six) and the 8B tokenizer for NVIDIA.\n"]
    dist_tables(L, M); dist_tables(L, NV)
    # CAD
    L.append("## 2. CAD pilot: counts and gain vs the Transformer's gain\n")
    cad = {t: {r["id"]: r for r in map(json.loads, open(f"{F}/{t}_cad.jsonl"))} for t, _ in M[:5] if load(f"{F}/{t}_cad.jsonl")}
    ids = sorted(set.intersection(*[set(v) for v in cad.values()]))
    alphas = [0.25, 0.5, 1.0, 2.0]
    rng = random.Random(1); dev = set(rng.sample(ids, len(ids) // 2)); test = [i for i in ids if i not in dev]
    L.append("x/n for the name-only-in-cross-file-context examples, a=0 vs a=0.5:\n")
    for t, d in cad.items():
        s = [i for i in ids if d[i]["loc"] == "ctx"]
        L.append(f"- {t}: {sum(d[i]['a0.0']['prefix'] for i in s)}/{len(s)} -> {sum(d[i]['a0.5']['prefix'] for i in s)}/{len(s)}"
                 f" (fixed {sum((not d[i]['a0.0']['prefix']) and d[i]['a0.5']['prefix'] for i in s)},"
                 f" broken {sum(d[i]['a0.0']['prefix'] and not d[i]['a0.5']['prefix'] for i in s)})")
    L.append("")
    # choose a on dev (all locations, overall prefix acc, per model), report on test
    L.append("a chosen per model on a random half (dev, all examples); reported on the other half (test). "
             "Gain = acc(a) − acc(0); gain diff = linear gain − Transformer gain (Transformer at its own dev-chosen a), paired 95% CI.\n")
    L.append("| model | chosen a | test gain, all | test gain, ctx-only | gain diff vs TF, all | gain diff vs TF, ctx-only |")
    L.append("|---|---|---|---|---|---|")
    choice = {}
    for t, d in cad.items():
        choice[t] = max(alphas, key=lambda a: sum(d[i][f"a{a}"]["prefix"] for i in dev))
    tf = cad["transformer"]
    for t, d in cad.items():
        a = choice[t]; row = [t, f"{a:g}"]
        g = lambda dd, aa, i: dd[i][f"a{aa}"]["prefix"] - dd[i]["a0.0"]["prefix"]
        for sub in (test, [i for i in test if d[i]["loc"] == "ctx"]):
            v = [g(d, a, i) for i in sub]; lo, hi = ci(v)
            row.append(f"{100*sum(v)/len(v):+.1f} [{lo:+.1f}, {hi:+.1f}] (n={len(v)})")
        for sub in (test, [i for i in test if d[i]["loc"] == "ctx"]):
            if t == "transformer":
                row.append("–"); continue
            v = [g(d, a, i) - g(tf, choice["transformer"], i) for i in sub]; lo, hi = ci(v)
            row.append(f"{100*sum(v)/len(v):+.1f} [{lo:+.1f}, {hi:+.1f}]")
        L.append("| " + " | ".join(row) + " |")
    L.append("")
    # gap before/after with CAD on both sides at fixed a=0.5, full set
    L.append("Gap vs Transformer, full set, fixed a=0.5 on both sides (a was picked after seeing results, so treat as exploratory):\n")
    L.append("| model | gap all, plain | gap all, both CAD | gap ctx-only, plain | gap ctx-only, both CAD | gain diff ctx-only [CI] |")
    L.append("|---|---|---|---|---|---|")
    for t, d in cad.items():
        if t == "transformer":
            continue
        cells = [t]
        for sub in (ids, [i for i in ids if d[i]["loc"] == "ctx"]):
            for a in ("a0.0", "a0.5"):
                cells.append(f"{100*sum(d[i][a]['prefix'] - tf[i][a]['prefix'] for i in sub)/len(sub):+.1f}")
        s = [i for i in ids if d[i]["loc"] == "ctx"]
        v = [(d[i]["a0.5"]["prefix"] - d[i]["a0.0"]["prefix"]) - (tf[i]["a0.5"]["prefix"] - tf[i]["a0.0"]["prefix"]) for i in s]
        lo, hi = ci(v); cells.append(f"{100*sum(v)/len(v):+.1f} [{lo:+.1f}, {hi:+.1f}]")
        L.append("| " + " | ".join(cells) + " |")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/benchmarks/bench_followup.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
