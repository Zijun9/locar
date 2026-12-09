"""Summary of diag_rb_vs_cc (GDN P1, CCEval xfile vs RepoBench rbxfile). Merges the shard files, adds gate firing during
the first identifier from the TPU runs, and splits P1's teacher-forced prefix gain by whether the gold name was selected
in the cache within budget (DIAGNOSTIC: gold used to locate the name's tokens only).
  python tpu/analyze_diag_rb_vs_cc.py   ->  $RESULTS/diag_rb_vs_cc.md (+ merged diag_rb_vs_cc.json)
"""
import glob
import json
import os
import statistics as st

from analyze_fix import R, ci


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(R, "diag_rb_vs_cc.part*.json"))):
        rows += json.load(open(f))
    json.dump(rows, open(os.path.join(R, "diag_rb_vs_cc.json"), "w"))
    fire = {"cc": load(os.path.join(R, "bench_fix", "gdn_vwbb_vwbb0.5s.jsonl")),
            "rb": load(os.path.join(R, "bench_fix", "gdn_vwbb_rbxfile_vwbb0.5.jsonl"))}
    out = ["# GDN P1: CrossCodeEval xfile vs RepoBench rbxfile (diagnostic; gold used only to locate the name)\n",
           "| quantity | CCEval xfile | RepoBench rbxfile |\n|---|---|---|"]
    S = {s: [r for r in rows if r["set"] == s] for s in ("cc", "rb")}
    def line(label, f):
        out.append(f"| {label} | " + " | ".join(f(S[s], s) for s in ("cc", "rb")) + " |")
    line("items", lambda v, s: str(len(v)))
    line("gate fired during the first identifier (items, TPU run)", lambda v, s: f"{100 * sum(fire[s].get(r['id'], {}).get('vwb_fired', 0) > 0 for r in v) / max(1, sum(r['id'] in fire[s] for r in v)):.1f}%")
    line("fired / on layer-steps", lambda v, s: f"{100 * sum(fire[s].get(r['id'], {}).get('vwb_fired', 0) for r in v) / max(1e-9, sum(fire[s].get(r['id'], {}).get('vwb_on', 0) for r in v)):.1f}%")
    line("gold name token cached (in the 256 identifier slots)", lambda v, s: f"{100 * sum(r['name_cached'] for r in v) / len(v):.1f}%")
    line("gold name token selected within budget (any key layer / head)", lambda v, s: f"{100 * sum(r['name_selected'] for r in v) / len(v):.1f}%")
    line("cache size (median identifier tokens)", lambda v, s: f"{st.median(r['cache'] for r in v):.0f}")
    line("cross-file block length (median tokens)", lambda v, s: f"{st.median(r['block_tok'] for r in v):.0f}")
    line("distance last mention → call (median tokens)", lambda v, s: f"{st.median(r['dist'] for r in v if r['dist'] is not None):.0f}")
    line("plain first-subtoken correct", lambda v, s: f"{100 * sum(r['plain_first_ok'] for r in v) / len(v):.1f}%")
    line("P1 first-subtoken correct", lambda v, s: f"{100 * sum(r['p1_first_ok'] for r in v) / len(v):.1f}%")
    out.append("")
    # gain split on RB by name selected
    pl = load(os.path.join(R, "bench_fix", "gdn_vwbb_rbxfile_plain_tf.jsonl"))
    p1 = load(os.path.join(R, "bench_fix", "gdn_vwbb_rbxfile_vwbb0.5_tf.jsonl"))
    if pl and p1:
        out.append("RepoBench rbxfile, P1 teacher-forced prefix gain by whether the gold name was selected in the cache:\n")
        out.append("| subset | n | plain prefix | P1 − plain |\n|---|---|---|---|")
        for lab, keep in (("name selected", lambda r: r["name_selected"]), ("name cached, not selected", lambda r: r["name_cached"] and not r["name_selected"]),
                          ("name not cached", lambda r: not r["name_cached"])):
            ids = [r["id"] for r in S["rb"] if keep(r) and r["id"] in pl and r["id"] in p1]
            if ids:
                out.append(f"| {lab} | {len(ids)} | {100 * sum(pl[i]['prefix'] for i in ids) / len(ids):.1f} | "
                           f"{ci([100.0 * (p1[i]['prefix'] - pl[i]['prefix']) for i in ids])} |")
        out.append("")
    p = os.path.join(R, "diag_rb_vs_cc.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
