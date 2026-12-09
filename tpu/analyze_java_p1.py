"""P1 (vwbb, tau 0.5) on CrossCodeEval Java, GDN / DN; Python-picked layers and settings, no re-pick (DN: both Sol
picks, md5 split). Plain = the same code path with tau 2. Buckets from the tf_eval Java rows (name only in the
cross-file block / in-file / absent). Metrics: first-id, and ES of the first generated line vs the first gold line
(bench_metrics' statement extraction is Python-only). Change vs plain, paired bootstrap 95% CI.
  python tpu/analyze_java_p1.py   ->  $RESULTS/p1_java.md
"""
import hashlib
import json
import os

from fuzzywuzzy import fuzz

from analyze_fix import R, bucket, ci, first


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def es(r, i):
    p = (r[i]["pred"] or "").lstrip("\n").split("\n")[0].strip()
    return fuzz.ratio(p, r[i]["gt"].split("\n")[0].strip())


def main():
    out = ["# P1 on CrossCodeEval Java (Python-picked layers / settings, no re-pick; same-path plain)\n"]
    h = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    for t, runs in (("gdn", ("vwbb_java_vwbb0.5", "vwbb_java_vwbb0.5")),
                    ("deltanet", ("vwbb_java_vwbb0.5_pickA", "vwbb_java_vwbb0.5_pickB"))):
        tf = load(os.path.join(R, "bench", f"{t}_cceval_java_ctx_full.jsonl"))
        plain = load(os.path.join(R, "bench_fix", f"{t}_vwbb_java_plainpath.jsonl"))
        A, B = load(os.path.join(R, "bench_fix", f"{t}_{runs[0]}.jsonl")), load(os.path.join(R, "bench_fix", f"{t}_{runs[1]}.jsonl"))
        if not (tf and plain and A and B):
            out.append(f"## {t}: not finished\n"); continue
        p1 = {i: (B[i] if h(i) == 0 else A[i]) for i in set(A) & set(B)}
        ids = [i for i in plain if i in p1 and i in tf and tf[i].get("name") and tf[i].get("prefix") is not None]
        fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
        out.append(f"## {t} (n={len(ids)})\n")
        out.append("| bucket | n | metric | plain | P1 − plain |\n|---|---|---|---|---|")
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
            for mname, f in (("first-id", fi), ("ES (first line)", es)):
                if s:
                    out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(plain, i) for i in s) / len(s):.1f} | "
                               f"{ci([f(p1, i) - f(plain, i) for i in s])} |")
        out.append("")
    p = os.path.join(R, "p1_java.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
