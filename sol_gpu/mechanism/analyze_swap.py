"""Table for raw_swap.py: on examples the model gets wrong naturally (none=0), rescue rate when a layer / block's
recurrent state is put back to its pre-span value with the name (real) vs the dummy-name donor (control);
real − control with paired bootstrap 95% CI. Writes sol_gpu/results/mechanism/bench_swap.md."""
import json
import os
import random

R = os.path.expanduser("~") + "/project/results/bench_mech"
M = [("gdn", "GDN"), ("deltanet", "DeltaNet"), ("gla", "GLA"), ("gdn_h3", "GDN hybrid 3-1")]


def ci(d, n=1000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(100 * sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def main():
    L = ["## Where the name is lost: layer-wise state restore (CrossCodeEval, name only in the cross-file context)\n",
         "Only examples the model gets wrong as is. Rescue = % that become right when the layer's recurrent state is put back "
         "to right before the span (real), vs the same with the name replaced by a dummy in the donor (control). "
         "Layers are numbered from 0. The restore uses the state at the exact moment after the snippet, which a real fix "
         "would not know, so it is an upper bound for a refresh-style fix.\n"]
    for t, lab in M + [(t + "sets", lab + ", joint layer sets (top5 picked on even-indexed examples)") for t, lab in M]:
        p = f"{R}/{t}_swap.jsonl"
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p)]
        wrong = [r for r in rows if r["none"] == 0]
        L.append(f"**{lab}**: {len(rows)} examples, natural accuracy {100*sum(r['none'] for r in rows)/len(rows):.1f}%, "
                 f"{len(wrong)} wrong\n")
        L.append("| restored | rescue, real | rescue, control | real − control [95% CI] |"); L.append("|---|---|---|---|")
        keys = [k for k in rows[0] if k not in ("id", "name", "span_tokens", "none") and not k.endswith("_ctrl")]
        keys = ["all"] + [k for k in keys if k.startswith("B")] + [k for k in keys if k.startswith("L")] + \
            [k for k in keys if k != "all" and not k.startswith(("B", "L"))]
        for k in keys:
            a = [r[k] for r in wrong]; c = [r[k + "_ctrl"] for r in wrong]
            d = [x - y for x, y in zip(a, c)]; lo, hi = ci(d)
            L.append(f"| {k} | {100*sum(a)/len(a):.1f} | {100*sum(c)/len(c):.1f} | {100*sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}] |")
        L.append("")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/mechanism/bench_swap.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
