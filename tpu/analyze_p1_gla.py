"""GLA-consistent P1 (fix_eval glaa / glac) with strict two-fold on Sol's halves. For each form: items of half h use
the runs with the layer set picked on the other half, and the (tau, c) picked on the other half's items (by first-id
over all of them, with those same runs); swap, pool. Items outside Sol's 363 take their md5 half. 1857 items with a
cross-file block; change vs plain GLA and vs combo (Sol picks, pooled), paired bootstrap 95% CI.
  python tpu/analyze_p1_gla.py   ->  $RESULTS/p1_gla.md
"""
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows

GRID = [(t, c) for t in ("0.5", "0.6") for c in ("0.25", "0.5", "1.0")]


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    plain = rows(os.path.join(R, "bench", "gla_cceval_ctx_full.jsonl"))
    combo = {}
    for sfx in ("_devpick", "_testpick"):
        combo.update(rows(os.path.join(R, "bench_fix", f"gla_combo{sfx}.jsonl")))
    out = ["# GLA-consistent P1, strict two-fold on Sol halves (generation, CrossCodeEval Python, 1857 items)\n"]
    for form in ("glaa", "glac"):
        runs = {(pk, t, c): rows(os.path.join(R, "bench_fix", f"gla_{form}_{pk}_t{t}_c{c}.jsonl"))
                for pk in ("pickA", "pickB") for t, c in GRID}
        if not all(runs.values()):
            out.append(f"## {form}: not finished ({sum(bool(v) for v in runs.values())}/{len(runs)} runs)\n"); continue
        ids = [i for i in combo if i in plain and "es" in plain[i] and plain[i].get("name")
               and all(i in v for v in runs.values())]
        half = {i: halves.get(i, int(hashlib.md5(i.encode()).hexdigest(), 16) % 2) for i in ids}
        fi = lambda r, i: first(r[i]["pred"], plain[i]["name"])
        es = lambda r, i: r[i]["es"]
        use, picks = {}, {}
        for h in (0, 1):
            pk = "pickB" if h == 0 else "pickA"          # half A (0) uses the set picked on B, and vice versa
            train = [i for i in ids if half[i] != h]
            best = max(GRID, key=lambda tc: sum(fi(runs[(pk, *tc)], i) for i in train))
            picks[h] = (pk, *best)
            for i in ids:
                if half[i] == h:
                    use[i] = runs[(pk, *best)][i]
        out.append(f"## {form} (n={len(ids)}; half A scored with {picks[0]}, half B with {picks[1]})\n")
        out.append("| bucket | n | metric | plain | P1-GLA vs plain | combo vs plain | P1-GLA − combo |\n|---|---|---|---|---|---|---|")
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", es)):
                out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(plain, i) for i in s) / len(s):.1f} | "
                           f"{ci([f(use, i) - f(plain, i) for i in s])} | {ci([f(combo, i) - f(plain, i) for i in s])} | "
                           f"{ci([f(use, i) - f(combo, i) for i in s])} |")
        out.append("\nPer setting, all 1857 items with pickA / pickB layers (ctx first-id, all ES vs plain): " + "; ".join(
            f"t{t} c{c}: " + " / ".join(
                f"{sum(fi(runs[(pk, t, c)], i) - fi(plain, i) for i in ids if bucket(plain[i]) == 'ctx') / max(1, sum(bucket(plain[i]) == 'ctx' for i in ids)):+.1f},"
                f"{sum(es(runs[(pk, t, c)], i) - es(plain, i) for i in ids) / len(ids):+.1f}" for pk in ("pickA", "pickB"))
            for t, c in GRID) + "\n")
    p = os.path.join(R, "p1_gla.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
