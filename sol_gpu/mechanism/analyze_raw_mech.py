"""Tables for raw_mech.py (CrossCodeEval, name only in the cross-file context):
time: name-copy accuracy (prefix metric) when the call line is placed right after the context chunk that mentions the
      name (0%), 25/50/75% of the way to the real completion point, and at the real point (100%).
mask: hybrids, attention blocked from the cross-file context vs not.
Writes sol_gpu/results/mechanism/bench_mech.md."""
import json
import os

R = os.path.expanduser("~") + "/project/results/bench_mech"
M = [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3-1"),
     ("gdn_h12", "GDN hybrid 12-1")]


def load(p):
    if not os.path.exists(p):
        return {}
    out = {}
    for l in open(p):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            break
        out[r["id"]] = r
    return out


def main():
    L = ["## Name fading on unmodified CrossCodeEval (name only in the cross-file context)\n",
         "Call line moved to t% of the way from the context chunk mentioning the name to the real completion point; "
         "prefix metric (rest of the name given its first token).\n"]
    data = {t: load(f"{R}/{t}_time.jsonl") for t, _ in M}
    data = {t: d for t, d in data.items() if d}
    keys = ["t0", "t25", "t50", "t75", "t100"]
    if data:
        common = set.intersection(*[{i for i, r in d.items() if all(k in r for k in keys)} for d in data.values()])
        ref = next(iter(data.values()))
        toks = [sum(ref[i][f"{k}_tokens"] for i in common) / max(1, len(common)) for k in keys]
        L.append(f"{len(common)} examples; mean tokens between the mention chunk and the call: " +
                 ", ".join(f"{k}: {v:.0f}" for k, v in zip(keys, toks)) + "\n")
        L.append("| model | " + " | ".join(keys) + " |"); L.append("|---|" + "---|" * len(keys))
        for t, lab in M:
            if t in data:
                d = data[t]
                L.append(f"| {lab} | " + " | ".join(f"{100*sum(d[i][k]['prefix'] for i in common)/len(common):.1f}" for k in keys) + " |")
    L.append("\n## Attention masking on unmodified CrossCodeEval (hybrids; name only in the cross-file context)\n")
    L.append("| model | n | no masking | attention cannot see the cross-file context |"); L.append("|---|---|---|---|")
    for t, lab in M + [("nv_hybrid", "Mamba-2-Hybrid 8B")]:
        d = load(f"{R}/{t}_mask.jsonl")
        if d:
            v = list(d.values())
            L.append(f"| {lab} | {len(v)} | {100*sum(r['none']['prefix'] for r in v)/len(v):.1f} | "
                     f"{100*sum(r['attn_no_ctx']['prefix'] for r in v)/len(v):.1f} |")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/mechanism/bench_mech.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
