"""RepoBench v1.1 Java cross-file-only (tpu/rbxfile_java.py: cross_file_first 569, cross_file_random 314 with ids
prefixed rand_), experiments/v3m_extensions.md §5. Python-trained v3m, no retraining, Python layer picks (DN and
fla-hub DN composed by md5 of the item id), vs the same-path plain (fix_eval vwbb tau 2, one chip); m-a-p T and
fla-hub T plain for reference. Generation first-id and ES (repobench scoring), teacher-forced prefix; per set and
pooled; paired bootstrap 95% CI. Pass: pooled first-id CI > 0 and ES not significantly negative.
  python tpu/analyze_rbjava.py  ->  $RESULTS/rbjava.md
"""
import hashlib
import json
import os

import bench_metrics as BM
from analyze_xnames import ci3, fid, pre
from analyze_scoreboard import fmt

R = os.environ.get("RESULTS", "results_tpu")
md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2


def load(tag, name, tf=False):
    p = os.path.join(R, "bench_fix", f"{tag}_vwbb_xn_rbj_{name}{'_tf' if tf else ''}.jsonl")
    if not os.path.exists(p):
        return {}
    d = {r["id"]: r for r in map(json.loads, open(p))}
    return d if tf else BM.score_rows(d, "repobench")


def comp(a, b):
    return {i: (b[i] if md5(i) == 0 else a[i]) for i in set(a) & set(b)} if a and b else {}


def main():
    sets = [("cross_file_first", lambda i: not i.startswith("rand_")), ("cross_file_random", lambda i: i.startswith("rand_")),
            ("pooled", lambda i: True)]
    T = {"map": (load("transformer", "transformer_plain"), load("transformer", "transformer_plain", True)),
         "fh": (load("fh_transformer_1.3b", "fh_transformer_plain"), load("fh_transformer_1.3b", "fh_transformer_plain", True))}
    M = [("m-a-p GDN", "map", load("gdn", "gdn_plain"), load("gdn", "gdn_plain", True), load("gdn", "gdn_v3m"), load("gdn", "gdn_v3m", True)),
         ("m-a-p DN", "map", load("deltanet", "deltanet_plain"), load("deltanet", "deltanet_plain", True),
          comp(load("deltanet", "deltanet_v3mA"), load("deltanet", "deltanet_v3mB")),
          comp(load("deltanet", "deltanet_v3mA", True), load("deltanet", "deltanet_v3mB", True))),
         ("fla-hub DN 1.3B", "fh", load("fh_deltanet_1.3b", "fh_deltanet_plain"), load("fh_deltanet_1.3b", "fh_deltanet_plain", True),
          comp(load("fh_deltanet_1.3b", "fh_deltanet_v3mh0"), load("fh_deltanet_1.3b", "fh_deltanet_v3mh1")),
          comp(load("fh_deltanet_1.3b", "fh_deltanet_v3mh0", True), load("fh_deltanet_1.3b", "fh_deltanet_v3mh1", True)))]
    out = ["# RepoBench Java cross-file-only (883 items): v3m (Python-trained, no retraining) vs same-path plain\n",
           "| model | set | n | T plain first-id / prefix | plain first-id | first-id change | plain prefix | prefix change (TF) | ES change |",
           "|---|---|---|---|---|---|---|---|---|"]
    for nm, g, pg, pt, vg, vt in M:
        if not (pg and vg):
            out.append(f"| {nm} | not finished |" + " – |" * 7); continue
        Tg, Tt = T[g]
        for sn, f in sets:
            gi = [i for i in vg if i in pg and f(i)]
            ti = [i for i in vt if i in pt and f(i)]
            tg = [i for i in gi if i in Tg]; tt = [i for i in ti if i in Tt]
            tref = (f"{sum(fid(Tg[i]) for i in tg) / len(tg):.1f} / {sum(pre(Tt[i]) for i in tt) / len(tt):.1f}"
                    if tg and tt else "–")
            out.append(f"| {nm} | {sn} | {len(gi)} | {tref} | {sum(fid(pg[i]) for i in gi) / len(gi):.1f} | "
                       f"{fmt(ci3([fid(vg[i]) - fid(pg[i]) for i in gi]))} | {sum(pre(pt[i]) for i in ti) / max(1, len(ti)):.1f} | "
                       f"{fmt(ci3([pre(vt[i]) - pre(pt[i]) for i in ti])) if ti else '–'} | "
                       f"{fmt(ci3([vg[i]['es'] - pg[i]['es'] for i in gi]))} |")
    TL = {"map": (load("transformer", "transformer_lora5L"), load("transformer", "transformer_lora5L", True)),
          "fh": (load("fh_transformer_1.3b", "fh_transformer_lora5L"), load("fh_transformer_1.3b", "fh_transformer_lora5L", True))}
    out += ["", "## Pooled: gap closed vs T plain and vs matched T + LoRA (rank 8, same path)\n",
            "| model | metric | plain | v3m | T plain | T + LoRA | closed vs T plain | closed vs T + LoRA |", "|---|---|---|---|---|---|---|---|"]
    for nm, g, pg, pt, vg, vt in M:
        if not (pg and vg):
            continue
        for met, P_, V_, f, Tr, Lr in (("first-id", pg, vg, fid, T[g][0], TL[g][0]), ("prefix", pt, vt, pre, T[g][1], TL[g][1])):
            ids = [i for i in V_ if i in P_ and i in Tr and (not Lr or i in Lr)]
            if not ids:
                continue
            a0, a1, t0 = (sum(f(D[i]) for i in ids) / len(ids) for D in (P_, V_, Tr))
            l0 = sum(f(Lr[i]) for i in ids) / len(ids) if Lr else None
            cl = lambda r: "–" if r is None else (f"{100 * (a1 - a0) / (r - a0):.0f}%" if r > a0 else "ref ≤ plain")
            out.append(f"| {nm} | {met} (n {len(ids)}) | {a0:.1f} | {a1:.1f} | {t0:.1f} | {'not run' if l0 is None else f'{l0:.1f}'} | {cl(t0)} | {cl(l0)} |")
    open(os.path.join(R, "rbjava.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
