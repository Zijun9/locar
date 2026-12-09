"""Table for rb_xfile.py: RepoBench cross-file-only identifiers, prefix metric with / without context, gap vs the group
Transformer (paired bootstrap 95% CI), and by distance from the last context mention. Writes sol_gpu/results/benchmarks/bench_rbxfile.md."""
import json
import os

from bench_metrics import boot_diff, mean

R = os.path.expanduser("~") + "/project/results/bench"
G = [[("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3-1"),
      ("gdn_h12", "GDN hybrid 12-1")],
     [("nv_transformer", "Transformer 8B"), ("nv_mamba2", "Mamba-2 8B"), ("nv_hybrid", "Mamba-2-Hybrid 8B")]]


def main():
    L = ["## RepoBench, identifiers only in the cross-file context (cross_file_first, 2k+4k; gold line prefix fed)\n"]
    for grp in G:
        d = {}
        for t, lab in grp:
            p = f"{R}/{t}_rbxfile.jsonl"
            if os.path.exists(p):
                d[t] = {r["id"]: {"c": int(r["ctx"]["prefix"]), "nc": int(r["noctx"]["prefix"]), "d": r["d_last"]} for r in map(json.loads, open(p))}
        if grp[0][0] not in d:
            continue
        ids = sorted(set.intersection(*[set(v) for v in d.values()]))
        ref = d[grp[0][0]]
        L.append(f"| model (n={len(ids)}) | with context | no context | gap vs {grp[0][1]} [95% CI] | <1024 tokens | ≥1024 tokens |")
        L.append("|---|---|---|---|---|---|")
        for t, lab in grp:
            if t not in d:
                continue
            c = d[t]; a = mean([c[i]["c"] for i in ids])
            cells = [f"{a:.1f}", f"{mean([c[i]['nc'] for i in ids]):.1f}"]
            if t == grp[0][0]:
                cells.append("–")
            else:
                lo, hi = boot_diff(c, ref, ids, "c", n=1000); cells.append(f"{a - mean([ref[i]['c'] for i in ids]):+.1f} [{lo:+.1f}, {hi:+.1f}]")
            for lo_, hi_ in ((0, 1024), (1024, 10 ** 9)):
                s = [i for i in ids if lo_ <= ref[i]["d"] < hi_]
                if t == grp[0][0]:
                    cells.append(f"{mean([c[i]['c'] for i in s]):.1f} (n={len(s)})")
                else:
                    l2, h2 = boot_diff(c, ref, s, "c", n=1000)
                    cells.append(f"{mean([c[i]['c'] for i in s]):.1f} ({mean([c[i]['c'] for i in s]) - mean([ref[i]['c'] for i in s]):+.1f} [{l2:+.1f}, {h2:+.1f}])")
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/benchmarks/bench_rbxfile.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
