"""Long Code Arena eval.txt (2360 items, --lang lca): v3m (Python CCEval-trained, no retraining) vs the same-path
plain (fix_eval vwbb tau 2, one chip), GDN and DN (DN picks A/B composed by md5 of the item id, as analyze_lca.py).
Buckets on the prompt the model sees (bench_eval.cceval_items, 2048-token budget, as fix_eval; gold name used for
scoring and bucketing only): xfile = name in the cross-file block, not in the in-file part, 2+ m-a-p tokens;
infile = name in the in-file part; none = neither. Reported separately: xfile prompts ending in a space or tab (the generation has to start the name
without its leading space, `experiments/long_code_arena.md`) and the other xfile prompts. The training-free cache
read-out (tau 0.5) is quoted from results_tpu/buckets_lca.md (its per-item rows are not on the VM).
  python tpu/analyze_lca_v3m.py   ->  $RESULTS/lca_v3m.md
"""
import hashlib
import json
import os

import bench_metrics as BM
from analyze_lca import first_id
from analyze_xnames import ci3
from analyze_scoreboard import fmt
from bench_eval import word_re

R = os.environ.get("RESULTS", "results_tpu")
D = os.path.join(os.environ.get("CCEVAL_DIR", os.path.expanduser("~/data/cceval/extracted")), "lca")
md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2


def load(f):
    p = os.path.join(R, "bench_fix", f)
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def lca_meta():
    """{item id: (target name, bucket xfile / infile / none / None, prompt ends in a space)} for eval.txt, buckets on
    the prompt the model sees (bench_eval.cceval_items, 2048-token budget)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("m-a-p/transformer_1.3B_baseline")
    ids = set(open(os.path.join(R, "lca_ids", "eval.txt")).read().split())
    import bench_eval
    bench_eval.CCEVAL = D   # = tf_eval.env_paths("lca"), without importing tf_eval (it patches fla on import)
    raw = {}
    for l in open(os.path.join(D, "line_completion.jsonl")):
        r = json.loads(l)
        raw[r["metadata"]["task_id"]] = (r["metadata"]["name"], r["prompt"][-1:] in (" ", "\t"))
    meta = {}
    for it in bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25", comment="#"):
        i = it["id"]
        if i not in ids or i not in raw:
            continue
        nm, endsp = raw[i]
        cf, inf = it["text"][:it["ctx_len"]], it["text"][it["ctx_len"]:]
        ini, inc = bool(word_re(nm).search(inf)), bool(word_re(nm).search(cf))
        b = "infile" if ini else ("xfile" if inc and len(tok(nm, add_special_tokens=False).input_ids) >= 2 else
                                  ("none" if not inc else None))
        meta[i] = (nm, b, endsp)
    return meta


def main():
    meta = lca_meta()
    BM.CC = os.path.join(D, "line_completion.jsonl")
    sc = lambda d: BM.score_rows(d, "cceval") if d else d
    out = ["# Long Code Arena eval.txt: v3m vs the same-path plain (fix_eval vwbb tau 2, one chip)\n",
           "Buckets: " + ", ".join(f"{b} {sum(1 for v in meta.values() if v[1] == b)}" for b in ("xfile", "infile", "none"))
           + f" (of {len(meta)}; analyze_lca.py on the T tf_eval rows: 604 / 1000 / 756)\n"]
    comp = lambda A, B: {i: (B[i] if md5(i) == 0 else A[i]) for i in set(A) & set(B)} if A and B else {}
    MT, ML = load("transformer_vwbb_lca_transformer_plain.jsonl"), load("transformer_vwbb_lca_transformer_lora5L.jsonl")
    FT, FL = load("fh_transformer_1.3b_vwbb_lca_fh_transformer_plain.jsonl"), load("fh_transformer_1.3b_vwbb_lca_fh_transformer_lora5L.jsonl")
    F2T, F2L = load("fh_transformer_2.7b_vwbb_lca_fh_transformer_2.7b_plain.jsonl"), load("fh_transformer_2.7b_vwbb_lca_fh_transformer_2.7b_lora5L.jsonl")
    s1, s2 = load("gdn_vwbb_lca_v3m_s1.jsonl"), load("gdn_vwbb_lca_v3m_s2.jsonl")
    arms = [("m-a-p GDN", load("gdn_vwbb_lca_plain1chip.jsonl"), load("gdn_vwbb_lca_v3m.jsonl"), MT, ML),
            ("m-a-p DN", load("deltanet_vwbb_lca_plain1chip.jsonl"),
             comp(load("deltanet_vwbb_lca_v3mA.jsonl"), load("deltanet_vwbb_lca_v3mB.jsonl")), MT, ML),
            ("fla-hub DN 1.3B", load("fh_deltanet_1.3b_vwbb_lca_fh_deltanet_plain.jsonl"),
             comp(load("fh_deltanet_1.3b_vwbb_lca_fh_deltanet_v3mh0.jsonl"), load("fh_deltanet_1.3b_vwbb_lca_fh_deltanet_v3mh1.jsonl")), FT, FL),
            ("fla-hub DN 2.7B", load("fh_deltanet_2.7b_vwbb_lca_fh_deltanet_2.7b_plain.jsonl"),
             comp(load("fh_deltanet_2.7b_vwbb_lca_fh_deltanet_2.7b_v3mh0.jsonl"), load("fh_deltanet_2.7b_vwbb_lca_fh_deltanet_2.7b_v3mh1.jsonl")), F2T, F2L)]
    if s1:
        arms.append(("m-a-p GDN seed 1", load("gdn_vwbb_lca_plain1chip.jsonl"), s1, MT, ML))
    if s2:
        arms.append(("m-a-p GDN seed 2", load("gdn_vwbb_lca_plain1chip.jsonl"), s2, MT, ML))
    d1 = comp(load("deltanet_vwbb_lca_v3mA_s1.jsonl"), load("deltanet_vwbb_lca_v3mB_s1.jsonl"))
    if d1:
        arms.append(("m-a-p DN seed 1", load("deltanet_vwbb_lca_plain1chip.jsonl"), d1, MT, ML))
    summ = ["## Cross-file-only summary: gap to the group's T and gap closed (first-id; xfile, and xfile without the space prompts)\n",
            "| model | subset | n | plain | v3m | T plain | T + LoRA | closed vs T plain | closed vs T + LoRA |", "|---|---|---|---|---|---|---|---|---|"]
    for nm, P, V, TP, TL in arms:
        if not (P and V):
            out.append(f"## {nm}: not finished\n"); continue
        P, V, TP, TL = sc(P), sc(V), sc(TP), sc(TL)
        it = [i for i in P if i in V and i in meta]
        fi = lambda r, i: first_id(r[i].get("pred"), meta[i][0])
        out.append(f"## {nm} (n={len(it)})\n")
        out.append("| subset | n | plain first-id | v3m − plain [95% CI] | plain ES | ES change [95% CI] |\n|---|---|---|---|---|---|")
        xf = [i for i in it if meta[i][1] == "xfile"]
        for lab, s in [("xfile", xf), ("infile", [i for i in it if meta[i][1] == "infile"]),
                       ("none", [i for i in it if meta[i][1] == "none"]), ("all", it),
                       ("xfile, prompt ends in a space", [i for i in xf if meta[i][2]]),
                       ("xfile, other prompts", [i for i in xf if not meta[i][2]])]:
            if s:
                out.append(f"| {lab} | {len(s)} | {sum(fi(P, i) for i in s) / len(s):.1f} | "
                           f"{fmt(ci3([fi(V, i) - fi(P, i) for i in s]))} | {sum(P[i]['es'] for i in s) / len(s):.1f} | "
                           f"{fmt(ci3([V[i]['es'] - P[i]['es'] for i in s]))} |")
        out.append("")
        for lab, s in [("xfile", xf), ("xfile, other prompts", [i for i in xf if not meta[i][2]])]:
            a0, a1 = sum(fi(P, i) for i in s) / len(s), sum(fi(V, i) for i in s) / len(s)
            ref = lambda R_: (sum(fi(R_, i) for i in s if i in R_) / max(1, sum(1 for i in s if i in R_))) if R_ else None
            t0, l0 = ref(TP), ref(TL)
            cl = lambda r: (f"{100 * (a1 - a0) / (r - a0):.0f}%" if r is not None and r > a0 else ("not run" if r is None else "ref ≤ plain"))
            summ.append(f"| {nm} | {lab} | {len(s)} | {a0:.1f} | {a1:.1f} | {'–' if t0 is None else f'{t0:.1f}'} | "
                        f"{'–' if l0 is None else f'{l0:.1f}'} | {cl(t0)} | {cl(l0)} |")
    out += [""] + summ
    open(os.path.join(R, "lca_v3m.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
