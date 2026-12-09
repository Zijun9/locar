"""Matched-harm comparison for refresh_pilot.py --out refreshgrid. For each method (localized layers, all layers, each
random 5-layer set): choose b on one half as the largest cross-file-only gain with in-file loss <= H points (H = 1, 3;
b = 0 if none qualifies), report gains on the other half, swap, pool. Localized layers are cross-fitted when two picks
exist (loc = half-A pick used on half-B examples, loc2 = half-B pick used on half-A examples); halves follow the
even/odd index of the ctx-only examples in raw_swap's file, other examples by their order. Also the full frontier.
Writes sol_gpu/results/fixes/bench_refreshgrid_{tag}.md."""
import os
import json
import random
import sys

F = os.path.expanduser("~") + "/project/results/bench_fix"
M = os.path.expanduser("~") + "/project/results/bench_mech"


def ci(d, n=1000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(100 * sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def acc(rows, c, loc):
    s = [r for r in rows if r["loc"] == loc]
    return 100 * sum(r[c]["prefix"] for r in s) / max(1, len(s))


def main(tag):
    rows = [json.loads(l) for l in open(f"{F}/{tag}_refreshgrid.jsonl")]
    swap_idx = {json.loads(l)["id"]: k for k, l in enumerate(open(f"{M}/{tag}_swap.jsonl"))}
    other = 0
    for r in rows:
        if r["id"] in swap_idx:
            r["half"] = swap_idx[r["id"]] % 2
        else:
            r["half"] = other % 2; other += 1
    H = [[r for r in rows if r["half"] == h] for h in (0, 1)]
    keys = [k for k in rows[0] if "_b" in k]
    fams = sorted({k.split("_b")[0] for k in keys})
    has2 = "loc2" in fams

    def fam_cfgs(f, h):  # configs of family f usable on test half h
        if f == "loc" and has2:
            return [k for k in keys if k.startswith("loc2_b")] if h == 0 else [k for k in keys if k.startswith("loc_b")]
        return [k for k in keys if k.split("_b")[0] == f]

    L = [f"## Refresh at matched harm ({tag})\n",
         "b chosen on one half (largest cross-file-only gain with in-file loss ≤ H), reported on the other half, swapped, pooled. "
         "Gains vs no refresh in points, paired 95% CI. Localized layers cross-fitted where the halves picked different sets.\n"]
    for Hmax in (1, 3):
        L.append(f"### in-file loss ≤ {Hmax}\n")
        L.append("| method | b picked (test A, test B) | cross-file only | in-file | not in prompt (1 in 4 sampled) |")
        L.append("|---|---|---|---|---|")
        res = {}
        for f in [x for x in fams if x != "loc2"]:
            picks, test = [], []
            for h in (0, 1):
                train = H[1 - h]
                cands = fam_cfgs(f, h)
                # choose b on the training half using the same b value (layer set for train half = the other pick)
                tr_cfgs = fam_cfgs(f, 1 - h)
                best, bg = None, 0.0
                for c in tr_cfgs:
                    g = acc(train, c, "ctx") - acc(train, "none", "ctx")
                    loss = acc(train, "none", "infile") - acc(train, c, "infile")
                    if loss <= Hmax and g > bg:
                        best, bg = c, g
                if best is None:
                    picks.append("0"); test += [(r, "none") for r in H[h]]; continue
                b = best.split("_b")[1]
                c_test = next(c for c in cands if c.split("_b")[1] == b)
                picks.append(b); test += [(r, c_test) for r in H[h]]
            cells = []
            for loc in ("ctx", "infile", "absent"):
                d = [r[c]["prefix"] - r["none"]["prefix"] for r, c in test if r["loc"] == loc]
                lo, hi = ci(d); cells.append(f"{100*sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}] (n={len(d)})")
            res[f] = test
            L.append(f"| {f} | {', '.join(picks)} | " + " | ".join(cells) + " |")
        rnd = sorted(100 * sum(r[c]["prefix"] - r["none"]["prefix"] for r, c in res[f] if r["loc"] == "ctx") /
                     sum(1 for r, c in res[f] if r["loc"] == "ctx") for f in res if f.startswith("rand"))
        if rnd:
            L.append(f"\nRandom 5-layer sets, cross-file gain at this harm level: {', '.join(f'{v:+.1f}' for v in rnd)}\n")
        # CAD with a chosen on the same split under the same constraint
        cad = {r["id"]: r for r in map(json.loads, open(f"{F}/{tag}_cad.jsonl"))}
        ok = [r for r in rows if r["id"] in cad]
        alphas = [k for k in cad[ok[0]["id"]] if k.startswith("a") and k != "a0.0"]
        ctest, cp = [], []
        for h in (0, 1):
            tr = [r for r in ok if r["half"] == 1 - h]
            def cacc(rs, a, loc):
                s_ = [r for r in rs if r["loc"] == loc]; return 100 * sum(cad[r["id"]][a]["prefix"] for r in s_) / max(1, len(s_))
            best, bg = "a0.0", 0.0
            for a in alphas:
                g = cacc(tr, a, "ctx") - cacc(tr, "a0.0", "ctx"); loss = cacc(tr, "a0.0", "infile") - cacc(tr, a, "infile")
                if loss <= Hmax and g > bg:
                    best, bg = a, g
            cp.append(best[1:]); ctest += [(r, best) for r in ok if r["half"] == h]
        cells = []
        for loc in ("ctx", "infile", "absent"):
            d = [cad[r["id"]][a]["prefix"] - cad[r["id"]]["a0.0"]["prefix"] for r, a in ctest if r["loc"] == loc]
            lo, hi = ci(d); cells.append(f"{100*sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}] (n={len(d)})")
        L.append(f"| CAD | a={', '.join(cp)} | " + " | ".join(cells) + " |")
        cadg = {r["id"]: cad[r["id"]][a]["prefix"] - cad[r["id"]]["a0.0"]["prefix"] for r, a in ctest}
        gain = lambda pairs: {r["id"]: r[c]["prefix"] - r["none"]["prefix"] for r, c in pairs}
        gl, ga = gain(res["loc"]), gain(res["all"])
        loc_of = {r["id"]: r["loc"] for r in rows}
        best_r = max([f for f in res if f.startswith("rand")], key=lambda f: sum(v for i, v in gain(res[f]).items() if loc_of[i] == "ctx"))
        gb = gain(res[best_r])
        L.append("\nPaired differences in gain [95% CI]:\n")
        for lab, g2, locs in (("5 layers − 24 layers", ga, ("ctx", "infile", "absent")), (f"5 layers − best random set ({best_r})", gb, ("ctx", "infile", "absent")),
                              ("refresh 5 layers − CAD", cadg, ("ctx", "infile", "absent"))):
            cs = []
            for loc in locs:
                d = [gl[i] - g2[i] for i in gl if i in g2 and loc_of[i] == loc]; lo, hi = ci(d)
                cs.append(f"{loc}: {100*sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}]")
            L.append(f"- {lab}: " + "; ".join(cs))
        L.append("")
        if "loc" in res and "all" in res:
            d = [(r[c]["prefix"] - r["none"]["prefix"]) - (r[c2]["prefix"] - r["none"]["prefix"])
                 for (r, c), (r2, c2) in zip(res["loc"], res["all"]) if r["loc"] == "ctx"]
            lo, hi = ci(d)
            L.append(f"Localized minus all-layer gain on cross-file-only: {100*sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}]\n")
    L.append("### Frontier (all examples; cross-file gain / in-file change / not-in-prompt change)\n")
    L.append("| config | cross-file | in-file | not in prompt |"); L.append("|---|---|---|---|")
    for c in ["none"] + keys:
        L.append(f"| {c} | {acc(rows, c, 'ctx') - acc(rows, 'none', 'ctx'):+.1f} | {acc(rows, c, 'infile') - acc(rows, 'none', 'infile'):+.1f} | "
                 f"{acc(rows, c, 'absent') - acc(rows, 'none', 'absent'):+.1f} |")
    open(os.path.expanduser("~") + f"/project/sol_gpu/results/fixes/bench_refreshgrid_{tag}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
