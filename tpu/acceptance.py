"""Acceptance check of the TPU port against the Sol (GPU, fla Triton) numbers in sol_gpu/results/benchmarks/bench_remember.md:
CrossCodeEval, name only in the cross-file context, names of 2+ tokens, prefix metric (first token given), ctx vs noctx
from tf_eval.py. Prints a markdown table; pass = |TPU - Sol| <= 3 points.

  python tpu/acceptance.py            # reads $RESULTS/bench/{tag}_cceval_{ctx,noctx}.jsonl
"""
import json
import os

SOL_DIFF = {"gla": "-42.4 [-47.9, -37.2]", "deltanet": "-17.6 [-22.3, -12.9]", "gdn": "-17.1 [-21.8, -12.4]",
            "gdn_h3": "+1.4 [-1.7, +4.4]", "gdn_h12": "-3.6 [-6.9, -0.6]",
            "nv_mamba2": "-3.9 [-6.7, -1.1]", "nv_hybrid": "-1.4 [-4.2, +1.1]"}   # README table 1 (Sol, vs the group's T)
SOL = {  # tag: (label, n, prefix acc) -- bench_remember.md; GDN / hybrids = 77.1 + README differences
    "transformer": ("Transformer", 363, 77.1), "gla": ("GLA", 363, 34.7), "deltanet": ("DeltaNet", 363, 59.5),
    "gdn": ("GDN", 363, 60.0), "gdn_h3": ("GDN hybrid 3-1", 363, 78.5), "gdn_h12": ("GDN hybrid 12-1", 363, 73.5),
    "nv_transformer": ("Transformer 8B", 358, 93.9), "nv_mamba2": ("Mamba-2 8B", 358, 89.9),
    "nv_hybrid": ("Mamba-2-Hybrid 8B", 358, 92.5),
}
R = os.path.join(os.environ.get("RESULTS", "results_tpu"), "bench")


def load(p):
    out = {}
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            out[r["id"]] = r
    return out


def main():
    import random
    L = ["| model | n (TPU) | prefix acc TPU | Sol | TPU - Sol | pass (<=3) | vs T, TPU [paired 95% CI] | vs T, Sol | median gain/token |",
         "|---|---|---|---|---|---|---|---|---|"]
    for tag, (lab, n_sol, acc_sol) in SOL.items():
        ref = "nv_transformer" if tag.startswith("nv_") else "transformer"
        T = load(f"{R}/{ref}_cceval_ctx.jsonl")
        c, nc = load(f"{R}/{tag}_cceval_ctx.jsonl"), load(f"{R}/{tag}_cceval_noctx.jsonl")
        ids = [i for i, r in c.items() if r.get("name_in_ctx") and not r.get("name_in_infile") and r.get("prefix") is not None
               and i in nc and nc[i].get("logprob_rest") is not None and r["name_ntok"] >= 2]
        if not ids:
            L.append(f"| {lab} | – | – | {acc_sol} | – | – | – |")
            continue
        acc = 100 * sum(c[i]["prefix"] for i in ids) / len(ids)
        g = sorted((c[i]["logprob_rest"] - nc[i]["logprob_rest"]) / (c[i]["name_ntok"] - 1) for i in ids)
        vs = "–"
        if tag != ref and T:
            both = [i for i in ids if i in T and T[i].get("prefix") is not None]
            d = [int(c[i]["prefix"]) - int(T[i]["prefix"]) for i in both]
            rng = random.Random(0)
            bs = sorted(100 * sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
            vs = f"{100 * sum(d) / len(d):+.1f} [{bs[50]:+.1f}, {bs[1949]:+.1f}]"
        L.append(f"| {lab} | {len(ids)} | {acc:.1f} | {acc_sol} | {acc - acc_sol:+.1f} | "
                 f"{'yes' if abs(acc - acc_sol) <= 3 else 'NO'} | {vs} | {SOL_DIFF.get(tag, '–')} | {g[len(g) // 2]:.2f} |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
