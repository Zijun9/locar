"""Controls for the v3m learned read-out (experiments/attention_branch_pilot.md, amendment 3 and the 18:34 checks).
CCEval 1857 (generation), change vs the same model's plain one-chip run, paired bootstrap 95% CI.
  - parameter-matched LoRA at the same layers; v3m at 5 random / 5 lowest-share layers (GDN): v3m minus each
  - Transformer references: plain, LoRA L17 50M (all-token loss), LoRA at five layers 10M (copy x10, matched), per group
  - irrelevant block (--swap_block): v3m vs plain on the swapped prompt (should be ~0)
  - fake name in the block (--fake_prompt, diagnostic): share of xfile items whose first identifier is the fake name
  - GLA (m-a-p, fla-hub) v3m, fold-clean
  python tpu/analyze_controls.py   ->  $RESULTS/v3_controls.md
"""
import hashlib
import json
import os
import re

from analyze_fix import R, bucket, first, rows
from analyze_scoreboard import ci3, comp, fmt

md5 = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
br = lambda tag, n, mode="vwbb": rows(os.path.join(R, "bench_fix", f"{tag}_{mode}_br_{n}.jsonl"))


def first_word(p):
    m = re.match(r"\s*(\w+)", p or "")
    return m.group(1) if m else ""


def main():
    halves = json.load(open(os.path.join(R, "sol_halves.json")))
    sol = lambda i: halves.get(i, md5(i))
    out = ["# v3m controls (CCEval 1857 generation; change vs the same model's plain one-chip run)\n"]
    tf = rows(os.path.join(R, "bench", "gdn_cceval_ctx_full.jsonl"))
    fi = lambda q, i, t=tf: first(q[i]["pred"], t[i]["name"])
    plain = br("gdn", "gdn_plain1chip")
    v3 = br("gdn", "gdn_v3m_5L_10M")
    out.append("## GDN: capacity and placement\n")
    out.append("| run | xfile first-id vs plain | all ES vs plain | v3m(read-out layers) minus run, xfile first-id |\n|---|---|---|---|")
    for lab, r in (("v3m read-out layers {10,17,18,20,21}", v3), ("LoRA rank 8, same layers (655k)", br("gdn", "gdn_lora5L_10M")),
                   ("v3m random {8,9,14,16,23}", br("gdn", "gdn_v3m_rand5_10M")), ("v3m low share {9,11,13,16,23}", br("gdn", "gdn_v3m_low5_10M"))):
        if not r:
            out.append(f"| {lab} | not run | – | – |"); continue
        ids = [i for i in r if i in plain and i in tf and tf[i].get("name")]
        xs = [i for i in ids if bucket(tf[i]) == "ctx"]
        d = fmt(ci3([fi(v3, i) - fi(r, i) for i in xs if i in v3])) if r is not v3 else "–"
        out.append(f"| {lab} | {fmt(ci3([fi(r, i) - fi(plain, i) for i in xs]))} | {fmt(ci3([r[i]['es'] - plain[i]['es'] for i in ids]))} | {d} |")
    out.append("\n## Transformer references (xfile first-id, absolute) and gap closed by v3m on five layers\n")
    out.append("| group | model + v3m | plain | T plain | T + LoRA L17 50M | T + LoRA 5 layers 10M (matched) |\n|---|---|---|---|---|---|")
    groups = [("m-a-p", "gdn", "GDN", plain, v3, rows(os.path.join(R, "bench", "transformer_cceval_ctx_full.jsonl")),
               br("transformer", "transformer_lora_L17_50M", "cad"), br("transformer", "transformer_lora5L_10M", "cad"), None)]
    dA, dB = br("deltanet", "deltanet_v3m_5LA_10M"), br("deltanet", "deltanet_v3m_5LB_10M")
    groups.append(("m-a-p", "deltanet", "DN", br("deltanet", "deltanet_plain1chip"), comp(dA, dB, sol), groups[0][5], groups[0][6], groups[0][7], None))
    f0, f1 = br("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3m_5Lh0_10M"), br("fh_deltanet_1.3b", "fh_deltanet_1.3b_v3m_5Lh1_10M")
    fh = comp(f0, f1, md5) if f0 else {i: v for i, v in f1.items() if md5(i) == 0}
    groups.append(("fla-hub", "fh_deltanet_1.3b", "DN 1.3B" + ("" if f0 else " (half 0 only)"), br("fh_deltanet_1.3b", "fh_deltanet_1.3b_plain1chip"), fh,
                   rows(os.path.join(R, "bench", "fh_transformer_1.3b_cceval_ctx_full.jsonl")), {},
                   br("fh_transformer_1.3b", "fh_transformer_lora5L_10M", "cad"), None))
    for g, tag, nm, pl, run, T0, T1, T2, _ in groups:
        t = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
        xs = [i for i in run if i in pl and i in t and t[i].get("name") and bucket(t[i]) == "ctx"]
        if not xs:
            out.append(f"| {g} | {nm}: not run | | | | |"); continue
        acc = lambda q: sum(first(q[i]["pred"], t[i]["name"]) for i in xs if i in q) / max(1, sum(1 for i in xs if i in q))
        p0, p1 = acc(pl), acc(run)
        cell = lambda T: (f"{acc(T):.1f} ({100 * (p1 - p0) / (acc(T) - p0):.0f}%)" if T and acc(T) > p0 else ("–" if not T else f"{acc(T):.1f}"))
        out.append(f"| {g} | {nm} {p1:.1f} | {p0:.1f} | {cell(T0)} | {cell(T1)} | {cell(T2)} |")
    out.append("\n## Irrelevant block and fake name (diagnostics)\n")
    out.append("| model | irrelevant block: v3m − plain xfile first-id / all ES | fake name: xfile items whose first identifier is the fake name, plain → v3m |\n|---|---|---|")
    for nm, tag, base, run, keep in (("GDN", "gdn", "gdn_plain1chip", "gdn_v3m_5L_10M", lambda i: True),
                                     ("fla-hub DN 1.3B (half 0)", "fh_deltanet_1.3b", "fh_deltanet_1.3b_plain1chip", "fh_deltanet_1.3b_v3m_5Lh1_10M", lambda i: md5(i) == 0)):
        t = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
        ps, rs = br(tag, base + "_swap"), br(tag, run + "_swap")
        sw = "not run"
        if ps and rs:
            ids = [i for i in rs if i in ps and i in t and t[i].get("name") and keep(i)]
            sw = (f"{fmt(ci3([first(rs[i]['pred'], t[i]['name']) - first(ps[i]['pred'], t[i]['name']) for i in ids if bucket(t[i]) == 'ctx']))} / "
                  f"{fmt(ci3([rs[i]['es'] - ps[i]['es'] for i in ids]))}")
        pf = {r["id"]: r for r in map(json.loads, open(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_{base}_fake.jsonl")))} \
            if os.path.exists(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_{base}_fake.jsonl")) else {}
        rf = {r["id"]: r for r in map(json.loads, open(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_{run}_fake.jsonl")))} \
            if os.path.exists(os.path.join(R, "bench_fix", f"{tag}_vwbb_br_{run}_fake.jsonl")) else {}
        fk = "not run"
        if pf and rf:
            ids = [i for i in rf if i in pf and i in t and bucket(t[i]) == "ctx" and keep(i) and rf[i].get("fake")]
            hit = lambda q: 100.0 * sum(first_word(q[i]["pred"]) == q[i]["fake"] for i in ids) / max(1, len(ids))
            fk = f"{hit(pf):.1f}% → {hit(rf):.1f}% (n={len(ids)})"
        out.append(f"| {nm} | {sw} | {fk} |")
    out.append("\n## GLA with v3m (fold-clean)\n")
    out.append("| model | xfile first-id vs plain | all ES vs plain |\n|---|---|---|")
    for nm, tag, a, b, half in (("m-a-p GLA", "gla", "gla_v3m_5LA_10M", "gla_v3m_5LB_10M", sol),
                                ("fla-hub GLA 1.3B", "fh_gla_1.3b", "fh_gla_1.3b_v3m_5Lh0_10M", "fh_gla_1.3b_v3m_5Lh1_10M", md5)):
        t = rows(os.path.join(R, "bench", f"{tag}_cceval_ctx_full.jsonl"))
        pl, A, B = br(tag, f"{tag}_plain1chip"), br(tag, a), br(tag, b)
        if not (pl and A and B):
            out.append(f"| {nm} | not finished | – |"); continue
        run = comp(A, B, half)
        ids = [i for i in run if i in pl and i in t and t[i].get("name")]
        out.append(f"| {nm} | {fmt(ci3([first(run[i]['pred'], t[i]['name']) - first(pl[i]['pred'], t[i]['name']) for i in ids if bucket(t[i]) == 'ctx']))} | "
                   f"{fmt(ci3([run[i]['es'] - pl[i]['es'] for i in ids]))} |")
    open(os.path.join(R, "v3_controls.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
