"""NVIDIA 8B at 4k context (experiments/nv8b_long_context.md). Items: xfile under the 4k prompt for all three models
(name only in the cross-file block). Teacher-forced prefix (and generation first-id once the _4kgen runs exist), paired
bootstrap 95% CI of Mamba-2 − T and hybrid − T, overall and by distance from the name's last block occurrence to the
call (d_last of the Transformer row): < 1024 / 1024–2047 / ≥ 2048. The 2k reference (bench/nv_*_cceval_ctx.jsonl) on
the items common to both settings.
  python tpu/analyze_nv4k.py   ->  $RESULTS/nv8b_4k.md
"""
import json
import os
import re

from analyze_scoreboard import ci3, fmt

R = os.environ.get("RESULTS", "results_tpu")
TAGS = ("nv_transformer", "nv_mamba2", "nv_hybrid")


def load(tag, sfx):
    p = os.path.join(R, "bench", f"{tag}_cceval_ctx{sfx}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def first_ok(r):
    m = re.match(r"\s*(\w+)", r.get("pred") or "")
    return 100.0 * (m is not None and m.group(1) == r["name"])


def main():
    out = ["# NVIDIA 8B, CCEval xfile at 4k context (teacher-forced prefix; generation first-id when available)\n"]
    D = {t: load(t, "_4k") for t in TAGS}
    G = {t: load(t, "_4kgen") for t in TAGS}
    D2 = {t: load(t, "") for t in TAGS}
    xs = lambda d, i: d[i].get("name_in_ctx") and not d[i].get("name_in_infile") and d[i].get("prefix") is not None
    ids = [i for i in D["nv_transformer"] if all(i in D[t] and xs(D[t], i) for t in TAGS)]
    dist = {i: D["nv_transformer"][i].get("d_last") for i in ids}
    buckets = [("all", lambda d: True), ("< 1024", lambda d: d is not None and d < 1024),
               ("1024–2047", lambda d: d is not None and 1024 <= d < 2048), ("≥ 2048", lambda d: d is not None and d >= 2048)]
    out.append(f"Items: {len(ids)} (xfile for all three at 4k).\n")
    out.append("| distance | n | T prefix | Mamba-2 − T | hybrid − T | T first-id | Mamba-2 − T (first-id) | hybrid − T (first-id) |")
    out.append("|---|---|---|---|---|---|---|---|")
    pf = lambda t, i: 100.0 * bool(D[t][i]["prefix"])
    for lab, keep in buckets:
        s = [i for i in ids if keep(dist[i])]
        if not s:
            out.append(f"| {lab} | 0 | – | – | – | – | – | – |"); continue
        row = f"| {lab} | {len(s)} | {sum(pf('nv_transformer', i) for i in s) / len(s):.1f} | " \
              f"{fmt(ci3([pf('nv_mamba2', i) - pf('nv_transformer', i) for i in s]))} | {fmt(ci3([pf('nv_hybrid', i) - pf('nv_transformer', i) for i in s]))} | "
        g = [i for i in s if all(i in G[t] and "pred" in G[t][i] for t in TAGS)]
        if g:
            fo = lambda t, i: first_ok(G[t][i])
            row += (f"{sum(fo('nv_transformer', i) for i in g) / len(g):.1f} | {fmt(ci3([fo('nv_mamba2', i) - fo('nv_transformer', i) for i in g]))} | "
                    f"{fmt(ci3([fo('nv_hybrid', i) - fo('nv_transformer', i) for i in g]))} |")
        else:
            row += "– | – | – |"
        out.append(row + (" (n < 40: no conclusion)" if len(s) < 40 else ""))
    c = [i for i in ids if all(i in D2[t] and D2[t][i].get("prefix") is not None for t in TAGS)]
    if c:
        p2 = lambda t, i: 100.0 * bool(D2[t][i]["prefix"])
        out.append(f"\n2k reference on the {len(c)} items present in both settings: Mamba-2 − T at 2k "
                   f"{fmt(ci3([p2('nv_mamba2', i) - p2('nv_transformer', i) for i in c]))}, at 4k "
                   f"{fmt(ci3([pf('nv_mamba2', i) - pf('nv_transformer', i) for i in c]))}; hybrid − T at 2k "
                   f"{fmt(ci3([p2('nv_hybrid', i) - p2('nv_transformer', i) for i in c]))}, at 4k "
                   f"{fmt(ci3([pf('nv_hybrid', i) - pf('nv_transformer', i) for i in c]))}.")
    open(os.path.join(R, "nv8b_4k.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
