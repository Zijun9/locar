"""Cache read-out on fla-hub DeltaNet (SlimPajama; second training-data group). Layers from the retention-based rule on
md5 halves (tpu/flahub_gate.py): items of half h use the set picked on the other half. GDN settings (vwbb, tau 0.5,
m 64, uncapped cache), no re-pick. 1857 CCEval items with a cross-file block; change vs the same-path plain.
  python tpu/analyze_flahub.py --tag fh_deltanet_1.3b   ->  $RESULTS/p1_flahub.md
"""
import argparse
import hashlib
import json
import os

from analyze_fix import R, bucket, ci, first, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="fh_deltanet_1.3b")
    ap.add_argument("--out", default="p1_flahub.md")
    ap.add_argument("--picks", default="flahub_gate.json", help="json with the layer picks to print")
    a = ap.parse_args()
    gate = json.load(open(os.path.join(R, a.picks))) if os.path.exists(os.path.join(R, a.picks)) else {}
    md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    out = [f"# Cache read-out on {a.tags} (generation, CrossCodeEval Python)\n"]
    if gate.get("label") == "unvalidated":
        out.append("Note: the retention-based layer rule passed the pre-registered check on m-a-p GDN but not on m-a-p DeltaNet; "
                   "these runs use a layer rule not validated on DeltaNet.\n")
    for t in a.tags.split(","):
        load = lambda s: rows(os.path.join(R, "bench_fix", f"{t}_vwbb_{s}.jsonl"))
        tf = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        pp, h0, h1 = load("plainpath"), load("retpick_h0"), load("retpick_h1")
        if not (pp and h0 and h1):
            out.append(f"## {t}: not finished\n"); continue
        p1 = {i: (h1[i] if md5(i) == 0 else h0[i]) for i in set(h0) & set(h1)}
        ids = [i for i in pp if i in p1 and i in tf and tf[i].get("name")]
        fi = lambda r, i: first(r[i]["pred"], tf[i]["name"])
        out.append(f"## {t} (n={len(ids)}; picks {gate.get('picks')})\n")
        out.append("| bucket | n | metric | plain | read-out − plain |\n|---|---|---|---|---|")
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(tf[i]) == bk]
            for mname, f in (("first-id", fi), ("ES", lambda r, i: r[i]["es"])):
                out.append(f"| {bk} | {len(s)} | {mname} | {sum(f(pp, i) for i in s) / len(s):.1f} | {ci([f(p1, i) - f(pp, i) for i in s])} |")
        out.append("")
    p = os.path.join(R, a.out)
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
