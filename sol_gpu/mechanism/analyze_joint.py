"""Joint layer-set restore (raw_swap.py --sets): rescue among examples wrong as is, real vs fake-name control, chosen set
evaluated split-half (chosen on one half by single-layer net rescue, scored on the other), and where it falls among the
random 5-layer sets. Writes sol_gpu/results/mechanism/bench_joint.md."""
import json
import os
import random

R = os.path.expanduser("~") + "/project/results/bench_mech"
SETS = {"gdn": {"A": "top5", "B": "top5"}, "deltanet": {"A": "topA", "B": "topB"}, "gla": {"A": "topA", "B": "topB"}}


def ci(d, n=1000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(100 * sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def net(rows, k):
    return 100 * sum(r[k] - r[k + "_ctrl"] for r in rows) / len(rows)


def main():
    L = ["## Joint layer restore (CrossCodeEval, name only in the cross-file context; layers from 0; upper bound for a refresh fix)\n",
         "Among examples wrong as is. Chosen 5 layers picked by single-layer net rescue on half A (even-indexed) and scored on "
         "half B (odd), and vice versa. Random = 20 random 5-layer sets on all wrong examples.\n"]
    for t, ch in SETS.items():
        p = f"{R}/{t}_swapsets.jsonl"
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p)]
        idx = {r["id"]: k for k, r in enumerate(json.loads(l) for l in open(f"{R}/{t}_swap.jsonl"))}
        wrong = [r for r in rows if r["none"] == 0]
        A = [r for r in wrong if idx[r["id"]] % 2 == 0]; B = [r for r in wrong if idx[r["id"]] % 2 == 1]
        L.append(f"**{t}**: {len(wrong)} wrong (half A {len(A)}, half B {len(B)})\n")
        L.append("| restored | n | rescue, real | rescue, control | net [95% CI] |"); L.append("|---|---|---|---|---|")
        for lab, k, sub in (("all linear layers", "all", wrong), (f"chosen on A ({ch['A']}), scored on B", ch["A"], B),
                            (f"chosen on B ({ch['B']}), scored on A", ch["B"], A)) + \
                (("17–21", "l17_21", wrong), ("17 only", "l17", wrong)) if t == "gdn" else \
                (("all linear layers", "all", wrong), (f"chosen on A ({ch['A']}), scored on B", ch["A"], B),
                 (f"chosen on B ({ch['B']}), scored on A", ch["B"], A)):
            if k not in sub[0]:
                continue
            d = [r[k] - r[k + "_ctrl"] for r in sub]; lo, hi = ci(d)
            L.append(f"| {lab} | {len(sub)} | {100*sum(r[k] for r in sub)/len(sub):.1f} | "
                     f"{100*sum(r[k+'_ctrl'] for r in sub)/len(sub):.1f} | {100*sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}] |")
        rk = sorted(k for k in rows[0] if k.startswith("rand") and not k.endswith("_ctrl"))
        rv = sorted(net(wrong, k) for k in rk)
        chosen = (net(B, ch["A"]) * len(B) + net(A, ch["B"]) * len(A)) / len(wrong)
        L.append(f"\nRandom 5-layer sets ({len(rv)}): net rescue min {rv[0]:.1f}, median {rv[len(rv)//2]:.1f}, max {rv[-1]:.1f}; "
                 f"chosen set (split-half, pooled) {chosen:.1f}, above {sum(v < chosen for v in rv)}/{len(rv)} random sets.\n")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/mechanism/bench_joint.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
