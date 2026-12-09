"""Remembered vs forgot on unmodified CrossCodeEval: for examples where the name is only in the cross-file context
(multi-token names), compare log p(rest of name | first token) with context vs without context (no-ctx run).
gain = lp_rest(ctx) - lp_rest(noctx), per token. Failures (prefix wrong) split into 'no trace' (gain < 0.5 nats/token)
vs 'partial trace' (gain >= 0.5 but still wrong). Writes sol_gpu/results/benchmarks/bench_remember.md."""
import os
import json
import random

R = os.path.expanduser("~") + "/project/results/bench"
M = [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3-1"),
     ("gdn_h12", "GDN hybrid 12-1"), ("nv_transformer", "Transformer 8B"), ("nv_mamba2", "Mamba-2 8B"), ("nv_hybrid", "Mamba-2-Hybrid 8B")]


def load(p):
    out = {}
    try:
        for l in open(p):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                break
            out[r["id"]] = r
    except FileNotFoundError:
        pass
    return out


def main():
    L = ["## Remembered vs forgot (CrossCodeEval, name only in the cross-file context, names of 2+ tokens)\n",
         "gain = per-token log-prob of the rest of the name with context minus without context (nats). "
         "'no trace' = failure with gain < 0.5.\n",
         "| model | n | prefix acc | median gain, all | failures | of which no trace | median gain, failures |",
         "|---|---|---|---|---|---|---|"]
    for t, lab in M:
        c, nc = load(f"{R}/{t}_cceval_ctx.jsonl"), load(f"{R}/{t}_cceval_noctx.jsonl")
        ids = [i for i, r in c.items() if r["name_in_ctx"] and not r["name_in_infile"] and r.get("prefix") is not None
               and i in nc and nc[i].get("logprob_rest") is not None and r["name_ntok"] >= 2]
        if len(nc) < 2665 or not ids:
            continue
        g = {i: (c[i]["logprob_rest"] - nc[i]["logprob_rest"]) / (c[i]["name_ntok"] - 1) for i in ids}
        fail = [i for i in ids if not c[i]["prefix"]]
        med = lambda v: sorted(v)[len(v) // 2] if v else float("nan")
        nt = sum(g[i] < 0.5 for i in fail)
        L.append(f"| {lab} | {len(ids)} | {100*sum(c[i]['prefix'] for i in ids)/len(ids):.1f} | {med(list(g.values())):.2f} | "
                 f"{len(fail)} | {nt} ({100*nt/max(1,len(fail)):.0f}%) | {med([g[i] for i in fail]):.2f} |")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/benchmarks/bench_remember.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
