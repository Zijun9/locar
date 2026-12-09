"""Tables 1-3 and figure 1 from results/controlled/*.jsonl.

Accuracy = exact match of the identifier (greedy, teacher-forced), two ways:
  prefix: first token of the name is given, model copies the rest   <- main metric for these models
  full:   model writes the whole name
Tables 1-2: "with definition" minus the same model's "definition removed" baseline, in points, with the paired
standard error over examples. Table 3: paired change vs the 16-def prompt without look-alikes.
All models are compared on the same examples (intersection of ids).
"""

import json
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.expanduser("~") + "/project/results/controlled"
FIG = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/figures"
# models are only compared inside their own group (same training data); the first model is the reference
GROUPS = [
    ("m-a-p 1.3B (same 100B FineWeb-Edu tokens)", "map",
     [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"),
      ("gdn_h3", "GDN hybrid 3:1"), ("gdn_h12", "GDN hybrid 12:1")]),
    ("NVIDIA 8B (same 3.5T tokens incl. code; layer counts differ)", "nvidia",
     [("nv_transformer", "Transformer 8B"), ("nv_mamba2", "Mamba-2 8B"), ("nv_hybrid", "Mamba-2-Hybrid 8B")]),
    ("Granite 4.0 1B base (dense vs Mamba-2 hybrid; width and position encoding also differ)", "granite",
     [("granite_dense", "Granite dense"), ("granite_hybrid", "Granite hybrid")]),
]
KS = [0, 4, 8, 16, 32]


def load(tag):
    p = f"{RES}/{tag}.jsonl"
    if not os.path.exists(p):
        return None
    rows = []
    for l in open(p):
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:  # run still going: last line may be half written
            break
    return rows


def paired(rows, a, b, metric):
    """mean of (a - b) in points and its standard error, over rows that have both conditions."""
    d = [100 * (r[a][metric] - (r[b][metric] if b else 0)) for r in rows if a in r and (b is None or b in r)]
    if not d:
        return float("nan"), float("nan"), 0
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    return m, sd / math.sqrt(len(d)), len(d)


def acc(rows, c, metric):
    v = [r[c][metric] for r in rows if c in r]
    return 100 * sum(v) / len(v) if v else float("nan")


def eff_distance(vals):
    """number of intervening defs where the gap first falls to half its K=0 value (linear interpolation)."""
    if not vals[0] > 0 or any(v != v for v in vals):
        return float("nan")
    half = vals[0] / 2
    for (k0, v0), (k1, v1) in zip(zip(KS, vals), zip(KS[1:], vals[1:])):
        if v1 <= half:
            return k0 + (k1 - k0) * (v0 - half) / (v0 - v1) if v0 != v1 else k1
    return float("inf")


def eff_ci(rows, metric, n_boot=500, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n_boot):
        s = [rows[rng.randrange(len(rows))] for _ in rows]
        out.append(eff_distance([paired(s, f"def{k}", f"nodef{k}", metric)[0] for k in KS]))
    out = sorted(x if x == x else float("inf") for x in out)
    return out[int(0.025 * n_boot)], out[int(0.975 * n_boot) - 1]


def fmt_eff(x):
    return "—" if x != x else (">32" if x == float("inf") else f"{x:.1f}")


def main():
    os.makedirs(FIG, exist_ok=True)
    lines = []
    for title, short, models in GROUPS:
        group(title, short, models, lines)
    open(os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/tables.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def group(title, short, MODELS, lines):
    data = {t: load(t) for t, _ in MODELS}
    missing = [t for t, d in data.items() if not d]
    data = {t: d for t, d in data.items() if d}
    P = lines.append
    P(f"# {title}\n")
    if not data:
        P("no results yet\n")
        return
    common = set.intersection(*[{r["id"] for r in d} for d in data.values()])
    data = {t: [r for r in d if r["id"] in common] for t, d in data.items()}
    ref_tag = MODELS[0][0]
    P(f"{len(common)} examples, same for every model" + (f"; no results yet for {missing}" if missing else ""))
    P("cells: gap = acc(with def) − acc(def removed), in points ± paired standard error; raw accuracy in brackets\n")

    for metric in ("prefix", "full"):
        P(f"## metric = {metric}\n")
        P("### Table 1: RepoBench's own layout (examples whose prompt fits in 2040 tokens, no name leak in the baseline)\n")
        P("| model | n | gap | acc | no-def | mean log p(name) | no-def log p |")
        P("|---|---|---|---|---|---|---|")
        for t, lab in MODELS:
            if t not in data: continue
            d = data[t]
            g, se, n = paired(d, "raw", "nodef_raw", metric)
            if n == 0:
                continue
            lp = [r["raw"]["logprob"] for r in d if "raw" in r]
            lpn = [r["nodef_raw"]["logprob"] for r in d if "raw" in r]
            mean = lambda v: sum(v) / len(v) if v else float("nan")
            P(f"| {lab} | {n} | {g:+.1f} ± {se:.1f} | {acc(d, 'raw', metric):.1f} | {acc(d, 'nodef_raw', metric):.1f} "
              f"| {mean(lp):.2f} | {mean(lpn):.2f} |")
        P("")
        P("### Table 2: number of intervening definitions (all prompts <= 2040 tokens)\n")
        P("| model | " + " | ".join(f"{k} defs" for k in KS) + " | 32 comments | eff. distance [95% CI] |")
        P("|---|" + "---|" * (len(KS) + 2))
        curves = {}
        for t, lab in MODELS:
            if t not in data: continue
            d = data[t]
            cells = [paired(d, f"def{k}", f"nodef{k}", metric) for k in KS]
            cg = paired(d, "cmt32", "nodef_cmt32", metric)
            vals = [c[0] for c in cells]
            curves[lab] = (vals, [c[1] for c in cells], cg)
            ed = eff_distance(vals)
            lo, hi = eff_ci(d, metric)
            P(f"| {lab} | " + " | ".join(f"{c[0]:+.1f} ± {c[1]:.1f} ({acc(d, f'def{k}', metric):.0f})" for c, k in zip(cells, KS))
              + f" | {cg[0]:+.1f} ± {cg[1]:.1f} ({acc(d, 'cmt32', metric):.0f}) | {fmt_eff(ed)} [{fmt_eff(lo)}, {fmt_eff(hi)}] |")
        P("")
        # is a model's drop really bigger than the Transformer's? paired bootstrap over the shared examples
        if ref_tag in data and len(data) > 1:
            P(f"### Table 2b: drop from 0 to K defs, compared with {MODELS[0][1]} (paired bootstrap, 95% CI)\n")
            P("drop = gap(0 defs) − gap(K defs); retained = gap(K defs) / gap(0 defs), i.e. relative to each model's own "
              "headroom above its no-def baseline.\n")
            P("| model | K | drop | drop − reference's drop [CI] | retained | retained − reference's [CI] |")
            P("|---|---|---|---|---|---|")
            ref = {r["id"]: r for r in data[ref_tag]}
            rng = random.Random(1)
            for t, lab in MODELS:
                if t not in data or t == ref_tag:
                    continue
                mine = {r["id"]: r for r in data[t]}
                idl = sorted(mine)

                def stats(ids_, k):
                    a = [mine[i] for i in ids_]; b = [ref[i] for i in ids_]
                    g0a, gka = paired(a, "def0", "nodef0", metric)[0], paired(a, f"def{k}", f"nodef{k}", metric)[0]
                    g0b, gkb = paired(b, "def0", "nodef0", metric)[0], paired(b, f"def{k}", f"nodef{k}", metric)[0]
                    ra = gka / g0a if g0a > 0 else float("nan")
                    rb = gkb / g0b if g0b > 0 else float("nan")
                    return g0a - gka, (g0a - gka) - (g0b - gkb), ra, ra - rb

                for k in (8, 16, 32):
                    drop, ddiff, ret, rdiff = stats(idl, k)
                    boots = [stats([idl[rng.randrange(len(idl))] for _ in idl], k) for _ in range(500)]
                    q = lambda v: (sorted(v)[12], sorted(v)[487])
                    dlo, dhi = q([x[1] for x in boots])
                    rlo, rhi = q([x[3] for x in boots if x[3] == x[3]] or [float("nan")] * 500)
                    P(f"| {lab} | {k} | {drop:+.1f} | {ddiff:+.1f} [{dlo:+.1f}, {dhi:+.1f}] | {ret:.2f} | {rdiff:+.2f} [{rlo:+.2f}, {rhi:+.2f}] |")
            P("")
        P("### Table 3: look-alike names among the 16 intervening definitions\n")
        P("Change vs the same 16-def prompt without look-alikes (negative = look-alikes hurt). "
          "Confusion = among prefix-wrong 3-look-alike prompts, share where the model wrote one of the look-alikes "
          "(first token given).\n")
        P("| model | acc, 0 look-alikes | 1 look-alike | 3 look-alikes | confusion at 3 | leak check: no-def 3 − no-def 0 |")
        P("|---|---|---|---|---|---|")
        for t, lab in MODELS:
            if t not in data or not any("sim3" in r for r in data[t]): continue
            d = data[t]
            s1 = paired(d, "sim1", "def16", metric)
            s3 = paired(d, "sim3", "def16", metric)
            leak = paired(d, "nodef_sim3", "nodef16", metric)
            wrong = [r for r in d if not r["sim3"]["prefix"] and r["sim3"].get("wrote") not in (None, r["name"])]
            conf = [r for r in wrong if r["sim3"]["wrote"] in r["sim_names"]["3"]]
            P(f"| {lab} | {acc(d, 'def16', metric):.1f} | {s1[0]:+.1f} ± {s1[1]:.1f} | {s3[0]:+.1f} ± {s3[1]:.1f} "
              f"| {100*len(conf)/max(1,len(wrong)):.1f}% ({len(conf)}/{len(wrong)}) | {leak[0]:+.1f} ± {leak[1]:.1f} |")
        P("")

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for lab, (vals, ses, cg) in curves.items():
            line = ax.errorbar(KS, vals, yerr=ses, marker="o", capsize=3, label=lab)
            ax.errorbar([32.8], [cg[0]], yerr=[cg[1]], marker="x", ms=8, capsize=3, color=line[0].get_color())
        ax.set_xlabel("intervening definitions between the target definition and the call")
        ax.set_ylabel("exact match − no-definition baseline (points)")
        ax.set_xticks(KS)
        ax.set_title(f"{title.split(' (')[0]}, RepoBench Python, n={len(common)}, metric={metric}\n"
                     "x = 32 comment lines of the same length instead of definitions (distance only)", fontsize=8)
        ax.axhline(0, color="gray", lw=0.6)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{FIG}/fig1_{short}_{metric}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
