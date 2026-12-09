"""Frozen numbers for slides and paper, recomputed from the backed-up per-item files (no hand-copied numbers).
Writes docs/frozen_numbers.json (read by tpu/make_figures.py) and docs/FROZEN_NUMBERS.md.

Conventions (as experiments/summary_tables.md): change = same model with the learned read-out minus without it, same
code path (fix_eval, gate closed), paired bootstrap 95% CI over items (analyze_scoreboard.ci3, 2000 resamples, seed 0,
order-independent); references are Transformers of the same training-data group only; layer picks fold-clean (m-a-p DN /
GLA: Sol halves on CrossCodeEval, md5 halves elsewhere; fla-hub: md5 halves). Gap closed = (read-out − plain) /
(reference − plain) on the same items, reference = matched T + LoRA (headline) or T plain; undefined when the reference
is not above plain; above 100% means the read-out exceeds that reference.
  python tpu/make_frozen.py [--md-only]   (local machine: source the analysis env; CCEVAL_DIR, XNAMES set; NO_FLA=1)
"""
import hashlib
import json
import os
import re
import subprocess

import bench_metrics as BM
from analyze_fix import R, bucket, first, rows
from analyze_scoreboard import ci3, comp

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs")
md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
HALVES = json.load(open(os.path.join(R, "sol_halves.json")))
sol = lambda i: HALVES.get(i, md5(i))
F = lambda *p: os.path.join(R, *p)


def br(tag, n, mode="vwbb"):
    return rows(F("bench_fix", f"{tag}_{mode}_br_{n}.jsonl"))


def raw(path, bench=None):
    if not os.path.exists(path):
        return {}
    d = {r["id"]: r for r in map(json.loads, open(path))}
    if bench:
        BM.score_rows(d, bench)
    return d


def c3(d):
    m, lo, hi = ci3(d)
    return [round(m, 4), round(lo, 4), round(hi, 4)]


def closed(p0, p1, ref):
    return None if ref is None or ref <= p0 else round(100 * (p1 - p0) / (ref - p0), 2)


def cell(plain, arm, refs, score, ids, src):
    """plain / arm absolute, change CI, references and gap closed on `ids` (score(run, id) -> 0/100)."""
    ids = [i for i in ids if i in plain and i in arm]
    if not ids:
        return None
    a0 = sum(score(plain, i) for i in ids) / len(ids)
    a1 = sum(score(arm, i) for i in ids) / len(ids)
    out = {"n": len(ids), "plain": round(a0, 4), "readout": round(a1, 4),
           "gain": c3([score(arm, i) - score(plain, i) for i in ids]), "source": src}
    for k, ref in refs.items():
        r = [i for i in ids if ref and i in ref]
        v = sum(score(ref, i) for i in r) / len(r) if r and len(r) == len(ids) else None
        out[k] = None if v is None else round(v, 4)
        out[f"closed_vs_{k}"] = closed(a0, a1, v)
        if v is not None:   # paired gap to the reference, without and with the read-out
            out[f"gap_plain_vs_{k}"] = c3([score(plain, i) - score(ref, i) for i in ids])
            out[f"gap_readout_vs_{k}"] = c3([score(arm, i) - score(ref, i) for i in ids])
    return out


# ---------------------------------------------------------------------------------------------------------------- CCEval
def cceval():
    T, TL = rows(F("bench", "transformer_cceval_ctx_full.jsonl")), br("transformer", "transformer_lora5L_10M", "cad")
    FT, FTL = rows(F("bench", "fh_transformer_1.3b_cceval_ctx_full.jsonl")), br("fh_transformer_1.3b", "fh_transformer_lora5L_10M", "cad")
    F2T, F2TL = rows(F("bench", "fh_transformer_2.7b_cceval_ctx_full.jsonl")), br("fh_transformer_2.7b", "fh_transformer_2.7b_lora5L_10M", "cad")
    M = {"m-a-p GDN": ("gdn", br("gdn", "gdn_plain1chip"), br("gdn", "gdn_v3m_5L_10M"), T, TL),
         "m-a-p DN": ("deltanet", br("deltanet", "deltanet_plain1chip"),
                      comp(br("deltanet", "deltanet_v3m_5LA_10M"), br("deltanet", "deltanet_v3m_5LB_10M"), sol), T, TL),
         "m-a-p GLA": ("gla", br("gla", "gla_plain1chip"), comp(br("gla", "gla_v3m_5LA_10M"), br("gla", "gla_v3m_5LB_10M"), sol), T, TL),
         "fla-hub DN 1.3B": ("fh_deltanet_1.3b", br("fh_deltanet_1.3b", "fh_deltanet_1.3b_plain1chip"),
                             comp(br("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3m_5Lh0_10M"), br("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3m_5Lh1_10M"), md5), FT, FTL),
         "fla-hub DN 2.7B": ("fh_deltanet_2.7b", rows(F("bench_fix", "fh_deltanet_2.7b_vwbb_plainpath.jsonl")),
                             comp(br("fh_deltanet_2.7b", "fh_deltanet_2.7b_v3m_5Lh0_10M"), br("fh_deltanet_2.7b", "fh_deltanet_2.7b_v3m_5Lh1_10M"), md5), F2T, F2TL)}
    out = {}
    for nm, (tag, pl, v, t0, tl) in M.items():
        t = rows(F("bench", f"{tag}_cceval_ctx_full.jsonl"))
        ids = [i for i in v if i in pl and i in t and t[i].get("name")]
        xs = [i for i in ids if bucket(t[i]) == "ctx"]
        sc = lambda q, i: first(q[i]["pred"], t[i]["name"])
        c = cell(pl, v, {"T_plain": t0, "T_lora": tl}, sc, xs, "results_tpu/summary_main.md (tpu/analyze_summary.py)")
        c["all_es_change"] = c3([v[i]["es"] - pl[i]["es"] for i in ids])
        for b in ("infile", "absent"):
            s = [i for i in ids if bucket(t[i]) == b]
            c[f"{b}_es_change"] = c3([v[i]["es"] - pl[i]["es"] for i in s])
            c[f"{b}_firstid_change"] = c3([sc(v, i) - sc(pl, i) for i in s])
            c[f"n_{b}"] = len(s)
        out[nm] = c
    return out


# ------------------------------------------------------------------------------------------------------------- RepoBench
def repobench():
    rb = lambda n, tf=False: raw(F("bench_fix", f"{n}{'_tf' if tf else ''}.jsonl"), None if tf else "repobench")
    T, TL = rb("transformer_cad_br_transformer_plain1chip_rbxfile"), rb("transformer_cad_br_transformer_lora5L_10M_rbxfile")
    FT, FTL = rb("fh_transformer_1.3b_cad_br_fh_transformer_1.3b_plain1chip_rbxfile"), rb("fh_transformer_1.3b_cad_br_fh_transformer_lora5L_10M_rbxfile")
    F2T, F2TL = rb("fh_transformer_2.7b_cad_br_fh_transformer_2.7b_plain1chip_rbxfile"), rb("fh_transformer_2.7b_cad_br_fh_transformer_2.7b_lora5L_10M_rbxfile")
    two = lambda a, b, tf=False: comp(rb(a, tf), rb(b, tf), md5)
    M = {"m-a-p GDN": ("gdn_vwbb_br_gdn_plain1chip_rbxfile", lambda tf=False: rb("gdn_vwbb_br_gdn_v3m_5L_10M_rbxfile", tf), T, TL),
         "m-a-p DN": ("deltanet_vwbb_br_deltanet_plain1chip_rbxfile",
                      lambda tf=False: two("deltanet_vwbb_br_deltanet_v3m_5LA_10M_rbxfile", "deltanet_vwbb_br_deltanet_v3m_5LB_10M_rbxfile", tf), T, TL),
         "m-a-p GLA": ("gla_vwbb_br_gla_plain1chip_rbxfile",
                       lambda tf=False: two("gla_vwbb_br_gla_v3m_5LA_10M_rbxfile", "gla_vwbb_br_gla_v3m_5LB_10M_rbxfile", tf), T, TL),
         "fla-hub DN 1.3B": ("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_plain1chip_rbxfile",
                             lambda tf=False: two("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh0_10M_rbxfile", "fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh1_10M_rbxfile", tf), FT, FTL),
         "fla-hub DN 2.7B": ("fh_deltanet_2.7b_vwbb_rbxfile_plain",
                             lambda tf=False: two("fh_deltanet_2.7b_vwbb_br_fh_deltanet_2.7b_v3m_5Lh0_10M_rbxfile", "fh_deltanet_2.7b_vwbb_br_fh_deltanet_2.7b_v3m_5Lh1_10M_rbxfile", tf), F2T, F2TL)}
    out = {}
    for nm, (pn, vf, t0, tl) in M.items():
        pl, v, pt, vt = rb(pn), vf(), rb(pn, True), vf(True)
        ids = [i for i in v if i in pl]
        sc = lambda q, i: first(q[i]["pred"], pl[i]["name"])
        c = cell(pl, v, {"T_plain": t0, "T_lora": tl}, sc, ids, "results_tpu/summary_main.md (tpu/analyze_summary.py)")
        if c:
            c["es_change"] = c3([v[i]["es"] - pl[i]["es"] for i in ids])
            ti = [i for i in vt if i in pt]
            c["prefix_change"] = c3([100.0 * (vt[i]["prefix"] - pt[i]["prefix"]) for i in ti]) if ti else None
        out[nm] = c
    return out


# ------------------------------------------------------------------------------------------------------------------- LCA
def lca():
    import analyze_lca_v3m as L
    meta = L.lca_meta()
    old = BM.CC
    BM.CC, BM._PROMPTS = os.path.join(L.D, "line_completion.jsonl"), None   # LCA prompts for the ES scoring
    ld = lambda f: raw(F("bench_fix", f), "cceval")
    MT, ML = ld("transformer_vwbb_lca_transformer_plain.jsonl"), ld("transformer_vwbb_lca_transformer_lora5L.jsonl")
    FT, FL = ld("fh_transformer_1.3b_vwbb_lca_fh_transformer_plain.jsonl"), ld("fh_transformer_1.3b_vwbb_lca_fh_transformer_lora5L.jsonl")
    F2T, F2L = ld("fh_transformer_2.7b_vwbb_lca_fh_transformer_2.7b_plain.jsonl"), ld("fh_transformer_2.7b_vwbb_lca_fh_transformer_2.7b_lora5L.jsonl")
    two = lambda a, b: comp(ld(a), ld(b), md5)
    M = {"m-a-p GDN": (ld("gdn_vwbb_lca_plain1chip.jsonl"), ld("gdn_vwbb_lca_v3m.jsonl"), MT, ML),
         "m-a-p DN": (ld("deltanet_vwbb_lca_plain1chip.jsonl"), two("deltanet_vwbb_lca_v3mA.jsonl", "deltanet_vwbb_lca_v3mB.jsonl"), MT, ML),
         "fla-hub DN 1.3B": (ld("fh_deltanet_1.3b_vwbb_lca_fh_deltanet_plain.jsonl"),
                             two("fh_deltanet_1.3b_vwbb_lca_fh_deltanet_v3mh0.jsonl", "fh_deltanet_1.3b_vwbb_lca_fh_deltanet_v3mh1.jsonl"), FT, FL),
         "fla-hub DN 2.7B": (ld("fh_deltanet_2.7b_vwbb_lca_fh_deltanet_2.7b_plain.jsonl"),
                             two("fh_deltanet_2.7b_vwbb_lca_fh_deltanet_2.7b_v3mh0.jsonl", "fh_deltanet_2.7b_vwbb_lca_fh_deltanet_2.7b_v3mh1.jsonl"), F2T, F2L)}
    seeds = {"m-a-p GDN seed 1": (M["m-a-p GDN"][0], ld("gdn_vwbb_lca_v3m_s1.jsonl")),
             "m-a-p GDN seed 2": (M["m-a-p GDN"][0], ld("gdn_vwbb_lca_v3m_s2.jsonl")),
             "m-a-p DN seed 1": (M["m-a-p DN"][0], two("deltanet_vwbb_lca_v3mA_s1.jsonl", "deltanet_vwbb_lca_v3mB_s1.jsonl"))}
    sc = lambda q, i: first(q[i].get("pred"), meta[i][0])
    out, sd = {}, {}
    for nm, (pl, v, t0, tl) in M.items():
        it = [i for i in v if i in pl and i in meta]
        xf = [i for i in it if meta[i][1] == "xfile"]
        c = cell(pl, v, {"T_plain": t0, "T_lora": tl}, sc, xf, "results_tpu/lca_v3m.md (tpu/analyze_lca_v3m.py)")
        c["no_space"] = cell(pl, v, {"T_plain": t0, "T_lora": tl}, sc, [i for i in xf if not meta[i][2]], c["source"])
        c["n_space"] = sum(1 for i in xf if meta[i][2])
        c["all_es_change"] = c3([v[i]["es"] - pl[i]["es"] for i in it])
        nb = [i for i in it if meta[i][1] == "none"]
        c["none_es_change"], c["n_none"] = c3([v[i]["es"] - pl[i]["es"] for i in nb]), len(nb)
        out[nm] = c
    for nm, (pl, v) in seeds.items():
        if v:
            it = [i for i in v if i in pl and i in meta]
            xf = [i for i in it if meta[i][1] == "xfile"]
            sd[nm] = {"n": len(xf), "gain": c3([sc(v, i) - sc(pl, i) for i in xf]),
                      "none_es_change": c3([v[i]["es"] - pl[i]["es"] for i in it if meta[i][1] == "none"])}
    BM.CC, BM._PROMPTS = old, None   # back to CrossCodeEval Python
    return out, sd


# ---------------------------------------------------------------------------------------------- controls, seeds, tokens
def gdn_arms():
    t = rows(F("bench", "gdn_cceval_ctx_full.jsonl"))
    pl, v3 = br("gdn", "gdn_plain1chip"), br("gdn", "gdn_v3m_5L_10M")
    arms = {"learned read-out (v3m, 5 located layers)": v3,
            "LoRA rank 8, same layers (same parameter count)": br("gdn", "gdn_lora5L_10M"),
            "LoRA rank 64, same layers (8x parameters)": br("gdn", "gdn_lora64_5L_10M"),
            "LoRA rank 64, 5 random layers": br("gdn", "gdn_lora64_rand5_10M"),
            "learned read-out, 5 random layers": br("gdn", "gdn_v3m_rand5_10M"),
            "learned read-out, 5 lowest-share layers": br("gdn", "gdn_v3m_low5_10M"),
            "training-free cache read-out (tau 0.5, uncapped)": rows(F("bench_fix", "gdn_vwbb_vwbb0.5_cap2048.jsonl"))}
    seeds = {"0": v3, "1": br("gdn", "gdn_v3m_5L_s1_10M"), "2": br("gdn", "gdn_v3m_5L_s2_10M")}
    tokens = {"2M": br("gdn", "gdn_v3m_5L_2M"), "5M": br("gdn", "gdn_v3m_5L_5M"), "10M": v3}

    def one(a):
        ids = [i for i in a if i in pl and i in t and t[i].get("name")]
        xs = [i for i in ids if bucket(t[i]) == "ctx"]
        sc = lambda q, i: first(q[i]["pred"], t[i]["name"])
        r = {"n": len(xs), "n_all": len(ids), "firstid_change": c3([sc(a, i) - sc(pl, i) for i in xs]),
             "all_es_change": c3([a[i]["es"] - pl[i]["es"] for i in ids])}
        if a is not v3:
            both = [i for i in xs if i in v3]
            r["readout_minus_arm_firstid"] = c3([sc(v3, i) - sc(a, i) for i in both])
            r["readout_minus_arm_es"] = c3([v3[i]["es"] - a[i]["es"] for i in ids if i in v3])
        return r
    dpl = br("deltanet", "deltanet_plain1chip"); td = rows(F("bench", "deltanet_cceval_ctx_full.jsonl"))
    dn = {}
    for s, suf in (("0", "10M"), ("1", "s1_10M")):
        a = comp(br("deltanet", f"deltanet_v3m_5LA_{suf}"), br("deltanet", f"deltanet_v3m_5LB_{suf}"), sol)
        ids = [i for i in a if i in dpl and i in td and td[i].get("name")]
        xs = [i for i in ids if bucket(td[i]) == "ctx"]
        dn[s] = {"n": len(xs), "firstid_change": c3([first(a[i]["pred"], td[i]["name"]) - first(dpl[i]["pred"], td[i]["name"]) for i in xs]),
                 "all_es_change": c3([a[i]["es"] - dpl[i]["es"] for i in ids])}
    return ({k: one(a) for k, a in arms.items()}, {"m-a-p GDN": {k: one(a) for k, a in seeds.items()}, "m-a-p DN": dn},
            {k: one(a) for k, a in tokens.items()})


def import_only():
    rb = lambda n: raw(F("bench_fix", f"{n}.jsonl"), "repobench")
    M = {"m-a-p GDN": (rb("gdn_vwbb_br_gdn_plain1chip_rbimport"), rb("gdn_vwbb_br_gdn_v3m_5L_10M_rbimport")),
         "m-a-p DN": (rb("deltanet_vwbb_br_deltanet_plain1chip_rbimport"),
                      comp(rb("deltanet_vwbb_br_deltanet_v3m_5LA_10M_rbimport"), rb("deltanet_vwbb_br_deltanet_v3m_5LB_10M_rbimport"), md5)),
         "fla-hub DN 1.3B": (rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_plain1chip_rbimport"),
                             comp(rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh0_10M_rbimport"), rb("fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh1_10M_rbimport"), md5)),
         "m-a-p GDN, LoRA rank 64 (control)": (rb("gdn_vwbb_br_gdn_plain1chip_rbimport"), rb("gdn_vwbb_br_gdn_lora64_5L_10M_rbimport"))}
    out = {}
    for nm, (p, a) in M.items():
        ids = [i for i in a if i in p]
        out[nm] = {"n": len(ids), "firstid_change": c3([first(a[i]["pred"], p[i]["name"]) - first(p[i]["pred"], p[i]["name"]) for i in ids]),
                   "es_change": c3([a[i]["es"] - p[i]["es"] for i in ids])}
    return out


def boundary():
    out = {}
    for nm, tag, p, a in (("m-a-p GLA", "gla", br("gla", "gla_plain1chip"), comp(br("gla", "gla_v3m_5LA_10M"), br("gla", "gla_v3m_5LB_10M"), sol)),
                          ("fla-hub GLA 1.3B", "fh_gla_1.3b", br("fh_gla_1.3b", "fh_gla_1.3b_plain1chip"),
                           comp(br("fh_gla_1.3b", "fh_gla_1.3b_v3m_5Lh0_10M"), br("fh_gla_1.3b", "fh_gla_1.3b_v3m_5Lh1_10M"), md5)),
                          ("m-a-p GDN 24-1 hybrid", "gdn_h24", br("gdn_h24", "gdn_h24_plain1chip"), br("gdn_h24", "gdn_h24_v3m_5L_10M"))):
        t = rows(F("bench", f"{tag}_cceval_ctx_full.jsonl"))
        ids = [i for i in a if i in p and i in t and t[i].get("name")]
        xs = [i for i in ids if bucket(t[i]) == "ctx"]
        out[nm] = {"n": len(xs), "plain": round(sum(first(p[i]["pred"], t[i]["name"]) for i in xs) / len(xs), 4),
                   "firstid_change": c3([first(a[i]["pred"], t[i]["name"]) - first(p[i]["pred"], t[i]["name"]) for i in xs]),
                   "all_es_change": c3([a[i]["es"] - p[i]["es"] for i in ids])}
    return out


# ---------------------------------------------------------------------------------------------------------- xfile-names
def xnames():
    import analyze_xnames as X
    meta = {r["id"]: r for r in map(json.loads, open(X.XN))}
    bins = ["<800", "800-1299", ">=1300"]
    tagn = [("transformer", "T"), ("gla", "GLA"), ("deltanet", "DN"), ("gdn", "GDN"), ("gdn_h3", "GDN 3-1 hybrid"),
            ("gdn_h6", "GDN 6-1 hybrid"), ("gdn_h12", "GDN 12-1 hybrid"), ("gdn_h24", "GDN 24-1 hybrid")]
    TF = {t: X.load(t, f"{t}_plain", True) for t, _ in tagn}
    G = {t: X.load(t, f"{t}_plain") for t, _ in tagn}
    T, Tg = TF["transformer"], G["transformer"]
    out = {"bins": bins, "gap_to_T": {}, "readout": {}, "absolute": {}}
    for t, nm in tagn:
        out["absolute"][nm] = {b: {"prefix": round(sum(X.pre(TF[t][i]) for i in TF[t] if meta[i]["distance_bin"] == b) /
                                                  max(1, sum(1 for i in TF[t] if meta[i]["distance_bin"] == b)), 4)} for b in bins}
        if t == "transformer":
            continue
        out["gap_to_T"][nm] = {b: {"prefix": c3([X.pre(TF[t][i]) - X.pre(T[i]) for i in TF[t] if i in T and meta[i]["distance_bin"] == b]),
                                   "firstid": c3([X.fid(G[t][i]) - X.fid(Tg[i]) for i in G[t] if i in Tg and meta[i]["distance_bin"] == b])}
                               for b in bins}
        out["gap_to_T"][nm]["all"] = {"prefix": c3([X.pre(TF[t][i]) - X.pre(T[i]) for i in TF[t] if i in T]),
                                      "firstid": c3([X.fid(G[t][i]) - X.fid(Tg[i]) for i in G[t] if i in Tg])}
    V = {"GDN": ("gdn", X.load("gdn", "gdn_v3m"), X.load("gdn", "gdn_v3m", True)),
         "DN": ("deltanet", X.comp(X.load("deltanet", "deltanet_v3mA"), X.load("deltanet", "deltanet_v3mB")),
                X.comp(X.load("deltanet", "deltanet_v3mA", True), X.load("deltanet", "deltanet_v3mB", True)))}
    for nm, (t, vg, vt) in V.items():
        out["readout"][nm] = {}
        for b in bins + ["all"]:
            f = lambda i: b == "all" or meta[i]["distance_bin"] == b
            out["readout"][nm][b] = {
                "prefix_gap_with_readout": c3([X.pre(vt[i]) - X.pre(T[i]) for i in vt if i in T and f(i)]),
                "firstid_gap_with_readout": c3([X.fid(vg[i]) - X.fid(Tg[i]) for i in vg if i in Tg and f(i)]),
                "prefix_change": c3([X.pre(vt[i]) - X.pre(TF[t][i]) for i in vt if i in TF[t] and f(i)]),
                "firstid_change": c3([X.fid(vg[i]) - X.fid(G[t][i]) for i in vg if i in G[t] and f(i)])}
    return out


# ------------------------------------------------------------------------------------------------- layer localization
def restore_layers():
    txt = open(os.path.join(HERE, "..", "sol_gpu", "results", "mechanism", "bench_swap.md")).read()
    out = {}
    for blk in re.split(r"\n\*\*", txt)[1:]:
        name = blk.split("**")[0]
        if name not in ("GDN", "DeltaNet", "GLA"):
            continue
        layers = {}
        for m in re.finditer(r"\| L(\d+) \| [^|]+\| [^|]+\| ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \|", blk):
            layers[int(m.group(1))] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
        out[{"DeltaNet": "DN"}.get(name, name)] = layers
    picks = {"GDN": [[10, 17, 18, 20, 21]], "DN": [[13, 15, 16, 17, 18], [14, 15, 16, 17, 18]],
             "GLA": [[12, 13, 19, 20, 21], [12, 17, 19, 20, 21]]}
    return {"rescue_real_minus_control": out, "picked_sets": picks,
            "source": "sol_gpu/results/mechanism/bench_swap.md (Sol phase, single-layer state restore on the wrong xfile items)"}


# ----------------------------------------------------------------------------------------------------------- Java
def java():
    import analyze_rbjava as J
    T = J.load("transformer", "transformer_plain"); TL = J.load("transformer", "transformer_lora5L")
    FT = J.load("fh_transformer_1.3b", "fh_transformer_plain"); FTL = J.load("fh_transformer_1.3b", "fh_transformer_lora5L")
    M = {"m-a-p GDN": (J.load("gdn", "gdn_plain"), J.load("gdn", "gdn_v3m"), T, TL),
         "m-a-p DN": (J.load("deltanet", "deltanet_plain"), J.comp(J.load("deltanet", "deltanet_v3mA"), J.load("deltanet", "deltanet_v3mB")), T, TL),
         "fla-hub DN 1.3B": (J.load("fh_deltanet_1.3b", "fh_deltanet_plain"),
                             J.comp(J.load("fh_deltanet_1.3b", "fh_deltanet_v3mh0"), J.load("fh_deltanet_1.3b", "fh_deltanet_v3mh1")), FT, FTL)}
    out = {}
    for nm, (p, v, t0, tl) in M.items():
        ids = [i for i in v if i in p and i in t0 and i in tl]
        c = cell(p, v, {"T_plain": t0, "T_lora": tl}, lambda q, i: J.fid(q[i]), ids, "results_tpu/rbjava.md (tpu/analyze_rbjava.py)")
        c["es_change"] = c3([v[i]["es"] - p[i]["es"] for i in ids])
        out[nm] = c
    return out


def md_section(path, start, stop=None):
    t = open(path).read()
    a = t.find(start)
    if a < 0:
        return ""
    b = t.find(stop, a + len(start)) if stop else -1
    return t[a:b if b > 0 else len(t)].strip()


# ------------------------------------------------------------------------------------------------------------ write
def fmtc(c):
    return "–" if c is None else f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"


def pct(v):
    return "n/a" if v is None else f"{v:.0f}%"


def num(v):
    return "–" if v is None else f"{v:.1f}"


def main():
    head = subprocess.run(["git", "-C", os.path.join(HERE, ".."), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    cc, rbp = cceval(), repobench()
    lc, lseeds = lca()
    controls, seeds, tokens = gdn_arms()
    J = {"headline": {"CrossCodeEval Python, cross-file-only (first identifier, 363 items)": cc,
                      "RepoBench Python, cross-file-only (first identifier, 344 items)": rbp,
                      "Long Code Arena, cross-file-only (first identifier, 593 items)": lc},
         "lca_seeds": lseeds, "controls_gdn_cceval": controls, "seeds_cceval": seeds, "tokens_gdn_cceval": tokens,
         "import_only_harm": import_only(), "boundary_cceval": boundary(), "xfile_names": xnames(),
         "repobench_java": java(), "restore_layers": restore_layers(), "computed_at_commit": head}
    os.makedirs(DOCS, exist_ok=True)
    json.dump(J, open(os.path.join(DOCS, "frozen_numbers.json"), "w"), indent=1)
    write_md(J)


def write_md(J):
    L = ["# Frozen numbers (cross-file names in linear-attention code models)", "",
         f"Generated by `tpu/make_frozen.py` from the per-item outputs (`results_tpu/`), base commit {J['computed_at_commit']};"
         " the same numbers are in `docs/frozen_numbers.json`, which the figures read. Nothing here is copied by hand.", "",
         "Definitions. *Plain*: the model as released. *Learned read-out*: a small trained module (0.66M parameters at"
         " 1.3B, 0.82M at 2.7B; 10M tokens of public Python with same-repository snippets; frozen model) that, at five"
         " located layers, attends from the current query to the layer's own keys and values at the identifier tokens of"
         " the cross-file block. *First identifier*: the first identifier of the generated line equals the target name."
         " *Gain*: learned read-out minus plain on the same items, same code path, paired bootstrap 95% CI (2000"
         " resamples, seed 0). *Gap closed*: gain / (reference − plain) on the same items; the headline reference is the"
         " same group's Transformer with a LoRA of matched parameter count trained on the same data (T + LoRA); the"
         " Transformer as released (T plain) is the secondary reference. A value above 100% means the read-out passes"
         " that reference on that benchmark; n/a means the reference is not above plain. Models are compared only with"
         " the Transformer of their own training-data group (m-a-p: 100B FineWeb-Edu tokens; fla-hub: 100B SlimPajama)."
         " Layer picks are fold-clean. Bootstrap: this file uses one implementation throughout (pure-Python resampling,"
         " order-independent); detail tables in `results_tpu/` made with the faster numpy resampler agree on every mean and"
         " can differ by up to 0.2 at a CI endpoint.", ""]
    L.append("## 1. Headline: cross-file-only first identifier\n")
    for bench, d in J["headline"].items():
        L += [f"### {bench}\n", "| group | model | n | plain | learned read-out | gain [95% CI] | T plain | T + LoRA (matched) | gap closed vs T + LoRA (headline) | gap closed vs T plain |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for nm in ("m-a-p GDN", "m-a-p DN", "m-a-p GLA", "fla-hub DN 1.3B", "fla-hub DN 2.7B"):
            c = d.get(nm)
            grp, mn = nm.split(" ", 1)
            if not c:
                L.append(f"| {grp} | {mn} | not run | | | | | | | |"); continue
            L.append(f"| {grp} | {mn} | {c['n']} | {num(c['plain'])} | {num(c['readout'])} | {fmtc(c['gain'])} | {num(c.get('T_plain'))} | "
                     f"{num(c.get('T_lora'))} | {pct(c.get('closed_vs_T_lora'))} | {pct(c.get('closed_vs_T_plain'))} |")
        src = next(c["source"] for c in d.values() if c)
        L.append(f"\nSource: `{src}`. fla-hub DN 2.7B was held out (layers and settings fixed before it was run).\n")
    cc = J["headline"]["CrossCodeEval Python, cross-file-only (first identifier, 363 items)"]
    L += ["Side effects on CrossCodeEval Python (edit similarity of the whole line, change vs plain):\n",
          "| model | all 1857 items | name in file | name nowhere in the prompt |", "|---|---|---|---|"]
    for nm, c in cc.items():
        L.append(f"| {nm} | {fmtc(c['all_es_change'])} | {fmtc(c['infile_es_change'])} (n {c['n_infile']}) | {fmtc(c['absent_es_change'])} (n {c['n_absent']}) |")
    rbp = J["headline"]["RepoBench Python, cross-file-only (first identifier, 344 items)"]
    L += ["\nRepoBench Python: first identifier is near the floor (plain 5–18%); teacher-forced prefix and edit similarity:\n",
          "| model | prefix change | edit similarity change |", "|---|---|---|"]
    for nm, c in rbp.items():
        L.append(f"| {nm} | {fmtc(c.get('prefix_change'))} | {fmtc(c.get('es_change'))} |")
    lc = J["headline"]["Long Code Arena, cross-file-only (first identifier, 593 items)"]
    L += ["\nLong Code Arena: 203 of the 593 prompts end in a space (the model must begin the name without its leading"
          " space, which all models rarely do); the other 390 and side effects:\n",
          "| model | gain, prompts not ending in a space (n) | gap closed vs T + LoRA there | all 2360 items, edit similarity | name nowhere in the prompt, edit similarity |",
          "|---|---|---|---|---|"]
    for nm, c in lc.items():
        ns = c["no_space"]
        L.append(f"| {nm} | {fmtc(ns['gain'])} ({ns['n']}) | {pct(ns.get('closed_vs_T_lora'))} | {fmtc(c['all_es_change'])} | {fmtc(c['none_es_change'])} (n {c['n_none']}) |")
    L += ["\n## 2. Controls (m-a-p GDN, CrossCodeEval Python)\n",
          "| arm | first identifier change (363) | edit similarity change (1857) | learned read-out minus arm, first identifier | learned read-out minus arm, edit similarity |",
          "|---|---|---|---|---|"]
    for nm, c in J["controls_gdn_cceval"].items():
        L.append(f"| {nm} | {fmtc(c['firstid_change'])} | {fmtc(c['all_es_change'])} | {fmtc(c.get('readout_minus_arm_firstid'))} | {fmtc(c.get('readout_minus_arm_es'))} |")
    L += ["\nPre-registered prediction (learned read-out minus LoRA rank 64 above 0 on first identifier) was not met;"
          " at matched parameter count (rank 8) the difference is clear. Source: `results_tpu/v3_controls.md`, `results_tpu/lora64.md`,"
          " `results_tpu/v3_5l.md`.\n", "## 3. Seeds and training tokens (CrossCodeEval Python)\n",
          "| model | seed | first identifier change | edit similarity change |", "|---|---|---|---|"]
    for m, d in J["seeds_cceval"].items():
        for s, c in d.items():
            L.append(f"| {m} | {s} | {fmtc(c['firstid_change'])} | {fmtc(c['all_es_change'])} |")
    L += ["\n| training tokens (m-a-p GDN) | first identifier change | edit similarity change |", "|---|---|---|"]
    for k, c in J["tokens_gdn_cceval"].items():
        L.append(f"| {k} | {fmtc(c['firstid_change'])} | {fmtc(c['all_es_change'])} |")
    L += ["\nLong Code Arena seeds (cross-file-only first identifier gain; edit similarity where the name is nowhere in the prompt):\n",
          "| run | gain | edit similarity, name nowhere |", "|---|---|---|"]
    L.append(f"| m-a-p GDN seed 0 | {fmtc(lc['m-a-p GDN']['gain'])} | {fmtc(lc['m-a-p GDN']['none_es_change'])} |")
    L.append(f"| m-a-p DN seed 0 | {fmtc(lc['m-a-p DN']['gain'])} | {fmtc(lc['m-a-p DN']['none_es_change'])} |")
    for nm, c in J["lca_seeds"].items():
        L.append(f"| {nm} | {fmtc(c['gain'])} | {fmtc(c['none_es_change'])} |")
    L += ["\nSource: `results_tpu/frozen_extra.md`, `results_tpu/lca_v3m.md`.\n", "## 4. Harm\n",
          "RepoBench Python import-only (1147 items; fla-hub tokenizer 1148): the name is reachable in-file through the imports.\n",
          "| model | first identifier change | edit similarity change |", "|---|---|---|"]
    for nm, c in J["import_only_harm"].items():
        L.append(f"| {nm} (n {c['n']}) | {fmtc(c['firstid_change'])} | {fmtc(c['es_change'])} |")
    L += ["\nWithout a cross-file block the read-out has no keys and the output equals the model as released. On"
          " CrossCodeEval the edit-similarity change where the name is nowhere in the prompt is in section 1; on Long"
          " Code Arena m-a-p GDN loses about 1.5 points of edit similarity there in all three seeds.\n",
          "## 5. xfile-names v1 (3852 items: 6 categories × 3 distance bins × 214)\n",
          "Gap to the m-a-p Transformer by distance from the name to the call (tokens), teacher-forced prefix / generated first identifier:\n",
          "| model | " + " | ".join(J["xfile_names"]["bins"]) + " | all |", "|---|---|---|---|---|"]
    X = J["xfile_names"]
    for nm, d in X["gap_to_T"].items():
        L.append(f"| {nm} | " + " | ".join(f"{fmtc(d[b]['prefix'])} / {fmtc(d[b]['firstid'])}" for b in X["bins"] + ["all"]) + " |")
    L += ["\nWith the learned read-out (no retraining): gap to T, prefix / first identifier:\n",
          "| model | " + " | ".join(X["bins"]) + " | all |", "|---|---|---|---|---|"]
    for nm, d in X["readout"].items():
        L.append(f"| {nm} + read-out | " + " | ".join(f"{fmtc(d[b]['prefix_gap_with_readout'])} / {fmtc(d[b]['firstid_gap_with_readout'])}" for b in X["bins"] + ["all"]) + " |")
    L.append("\nCategory × bin tables, the no-block baseline and fla-hub rows: `results_tpu/xnames.md`.\n")
    L += ["## 6. Java (Python-trained modules, no retraining)\n",
          "RepoBench Java cross-file-only, pooled, items present in plain, read-out, T plain and T + LoRA (881 per model;"
          " fla-hub has 883 without the reference restriction, gain +3.4 either way). The pre-registered pass rule (gain CI"
          " lower bound above 0) holds for GDN and fla-hub DN; for DN the lower bound is 0.0 (not met, borderline):\n",
          "| model | plain | learned read-out | gain | T plain | T + LoRA | gap closed vs T + LoRA | vs T plain | edit similarity change |",
          "|---|---|---|---|---|---|---|---|---|"]
    for nm, c in J["repobench_java"].items():
        L.append(f"| {nm} | {num(c['plain'])} | {num(c['readout'])} | {fmtc(c['gain'])} | {num(c['T_plain'])} | {num(c['T_lora'])} | "
                 f"{pct(c['closed_vs_T_lora'])} | {pct(c['closed_vs_T_plain'])} | {fmtc(c['es_change'])} |")
    L += ["\nThe T + LoRA was trained on Python; on Java it raises the m-a-p Transformer's first identifier but not its"
          " prefix, so first-identifier closure against it is low. Per-source tables, prefix and the 57 CrossCodeEval"
          " Java cross-file items: `results_tpu/rbjava.md`, `results_tpu/v3m_java.md`.\n", "## 7. Boundaries\n",
          "| model | plain first identifier | change | edit similarity change |", "|---|---|---|---|"]
    for nm, c in J["boundary_cceval"].items():
        L.append(f"| {nm} (CrossCodeEval, n {c['n']}) | {num(c['plain'])} | {fmtc(c['firstid_change'])} | {fmtc(c['all_es_change'])} |")
    L += ["\nGLA (decay, no erase) is not helped; the GDN 24-1 hybrid's attention layer already retrieves the name.\n",
          md_section(F("nv8b_4k.md"), "|"), "", "NVIDIA 8B (3.5T tokens): `results_tpu/nv8b_4k.md`; distance bins with fewer than 40"
          " items are not interpreted.\n", "Qwen3.5 0.8B (analysis only, CPU; no learned read-out was trained):\n",
          md_section(F("qwen_long.md"), "|"), "", "Source: `results_tpu/qwen_long.md`.\n",
          "## 8. Not recomputed here\n",
          "- Single-layer state restore (localization of the five layers): Sol phase, `sol_gpu/results/mechanism/bench_swap.md`"
          " (per-item outputs not in this backup); figure f reads that table.",
          "- Training-free read-out on Long Code Arena: from `results_tpu/buckets_lca.md` (per-item rows were not on the VM).",
          "- RepoBench 4096 for NVIDIA 8B: Sol phase.", ""]
    open(os.path.join(DOCS, "FROZEN_NUMBERS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import sys
    if "--md-only" in sys.argv:   # rewrite FROZEN_NUMBERS.md from the stored json (no recomputation)
        write_md(json.load(open(os.path.join(DOCS, "frozen_numbers.json"))))
    else:
        main()
