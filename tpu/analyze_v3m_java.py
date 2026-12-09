import os, json, hashlib
os.environ["CCEVAL_PY"] = os.path.join(os.environ.get("CCEVAL_DIR", os.path.expanduser("~/data/cceval/extracted")), "java", "line_completion.jsonl")
import bench_metrics as BM
from analyze_fix import R, bucket, first
from analyze_scoreboard import ci3, fmt, comp
BM.CC = os.environ["CCEVAL_PY"]; BM._PROMPTS = None
md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
def raw(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
def rows(p):
    d = raw(p); BM.score_rows(d, "cceval"); return d
out = ["# v3m on CCEval Java (Python-trained modules, no retraining, Python layer picks; vs same-path plain)\n",
       "| model | n | xfile n | plain xfile first-id | xfile first-id change | all ES | infile ES | absent ES |", "|---|---|---|---|---|---|---|---|"]
for nm, tag, tfref, pl, run in (("m-a-p GDN", "gdn", "gdn", "gdn_vwbb_br_gdn_plain1chip_java", ["gdn_vwbb_br_gdn_v3m_5L_10M_java"]),
                                ("m-a-p DN", "deltanet", "deltanet", "deltanet_vwbb_br_deltanet_plain1chip_java", ["deltanet_vwbb_br_deltanet_v3m_5LA_10M_java", "deltanet_vwbb_br_deltanet_v3m_5LB_10M_java"]),
                                ("fla-hub DN 1.3B (buckets from the GDN run)", "fh_deltanet_1.3b", "gdn", "fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_plain1chip_java", ["fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh0_10M_java", "fh_deltanet_1.3b_vwbb_br_fh_deltanet_1.3b_v3m_5Lh1_10M_java"])):
    t = raw(f"{R}/bench/{tfref}_cceval_java_ctx_full.jsonl")
    P = rows(f"{R}/bench_fix/{pl}.jsonl")
    V = rows(f"{R}/bench_fix/{run[0]}.jsonl") if len(run) == 1 else comp(rows(f"{R}/bench_fix/{run[0]}.jsonl"), rows(f"{R}/bench_fix/{run[1]}.jsonl"), md5)
    ids = [i for i in V if i in P and i in t and t[i].get("name") and "es" in V[i] and "es" in P[i]]
    xs = [i for i in ids if bucket(t[i]) == "ctx"]
    fi = lambda q, i: first(q[i]["pred"], t[i]["name"])
    es = lambda bk: fmt(ci3([V[i]["es"] - P[i]["es"] for i in ids if bk == "all" or bucket(t[i]) == bk]))
    out.append(f"| {nm} | {len(ids)} | {len(xs)} | {sum(fi(P, i) for i in xs) / max(1, len(xs)):.1f} | {fmt(ci3([fi(V, i) - fi(P, i) for i in xs])) if xs else '–'} | "
               f"{es('all')} | {es('infile')} | {es('absent')} |")
T = raw(f"{R}/bench/transformer_cceval_java_ctx_full.jsonl")
t = raw(f"{R}/bench/gdn_cceval_java_ctx_full.jsonl")
xs = [i for i in T if i in t and t[i].get("name") and bucket(t[i]) == "ctx" and "pred" in T[i]]
if xs:
    out.append(f"\nm-a-p Transformer on Java xfile ({len(xs)} items): first-id {sum(first(T[i]['pred'], t[i]['name']) for i in xs) / len(xs):.1f} (tf_eval).")
open(f"{R}/v3m_java.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
