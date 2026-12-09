"""P1 (fix_eval --mode vwb / vwbn / vwbb / ls): each setting vs the plain greedy run, plus a strict two-fold pick
over the settings (picked on one half by first-id over all items, reported on the other half, pooled), with the
pooled Sol refresh and repeat_filt (generation) on the same items for reference.
Metrics, buckets and CIs as analyze_fix.py (first-id, ES; ctx / infile / absent / all; paired bootstrap 95% CI).
  python tpu/analyze_p1.py --tags gdn [--kind trie]   ->  $RESULTS/{p1,trie}_{tags}.md
"""
import argparse
import hashlib
import os

from analyze_fix import R, bucket, ci, first, rows

ARMS_P1 = ["vwb_vwb0.3", "vwb_vwb0.5", "vwbn_vwbn0.3", "vwbn_vwbn0.5", "vwbb_vwbb0.3", "vwbb_vwbb0.5", "ls_ls0.1", "ls_ls1.0"]
ARMS_TRIE = ["trie1", "trie2", "trie4", "triehard"]       # tf_eval --trie_lam / --trie_hard (bench/, not bench_fix/)
ARMS = ARMS_P1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="gdn")
    ap.add_argument("--kind", default="p1", choices=["p1", "trie"])
    a = ap.parse_args()
    trie = a.kind == "trie"
    arm_names = ARMS_TRIE if trie else ARMS
    path = (lambda t, k: os.path.join(R, "bench", f"{t}_cceval_ctx_{k}.jsonl")) if trie else \
        (lambda t, k: os.path.join(R, "bench_fix", f"{t}_{k}.jsonl"))
    out = ["# " + ("Identifier-trie logit bonus (generation; lam by strict two-fold over the soft settings and hard)"
                   if trie else "P1: stored cross-file (k, v) read out with the state at the key layers") +
           " (CrossCodeEval Python)\n"]
    for t in a.tags.split(","):
        plain = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_full.jsonl"))
        arms = {k: rows(path(t, k)) for k in arm_names}
        arms = {k: v for k, v in arms.items() if v}
        if not plain or not arms:
            out.append(f"## {t}: not finished\n"); continue
        ref = {}
        d = {}
        for sfx in ("_devpick", "_testpick"):
            d.update(rows(os.path.join(R, "bench_fix", f"{t}_refresh{sfx}.jsonl")))
        if d:
            ref["refresh (Sol)"] = d
        for mode in ("cad", "combo"):
            d = {}
            for sfx in ("_devpick", "_testpick"):
                d.update(rows(os.path.join(R, "bench_fix", f"{t}_{mode}{sfx}.jsonl")))
            if d:
                ref[f"{mode} (Sol)"] = d
        rf = rows(os.path.join(R, "bench", f"{t}_cceval_ctx_repeatfiltgen.jsonl"))
        if rf:
            ref["repeat_filt"] = rf
        ids = [i for i in plain if "es" in plain[i] and plain[i].get("name") and all(i in v for v in arms.values())]
        fi = lambda r, i: first(r[i]["pred"], plain[i]["name"])
        es = lambda r, i: r[i]["es"]
        half = {i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in ids}
        pick, use = {}, {}
        for fold in (0, 1):
            dev = [i for i in ids if half[i] == fold]
            pick[fold] = max(arms, key=lambda k: sum(fi(arms[k], i) for i in dev))
            for i in ids:
                if half[i] != fold:
                    use[i] = arms[pick[fold]][i]
        cols = dict(arms)
        cols["two-fold pick"] = use
        partial = {}
        for k, v in ref.items():
            if all(i in v for i in ids):
                cols[k] = v
            else:
                partial[k] = v
        missing = [k for k in arm_names if k not in arms]
        out.append(f"## {t} (n={len(ids)}; two-fold picked {pick[0]} / {pick[1]}"
                   f"{'; not finished: ' + ', '.join(missing) if missing else ''})\n")
        out.append("Change vs plain greedy [paired 95% CI]:\n")
        out.append("| bucket | n | metric | plain | " + " | ".join(cols) + " |\n|---|---|---|---|" + "---|" * len(cols))
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(plain[i]) == bk]
            if not s:
                continue
            for mname, f in (("first-id", fi), ("ES", es)):
                base = sum(f(plain, i) for i in s) / len(s)
                cells = [ci([f(v, i) - f(plain, i) for i in s]) for v in cols.values()]
                out.append(f"| {bk} | {len(s)} | {mname} | {base:.1f} | " + " | ".join(cells) + " |")
        if partial:   # references that cover only part of the items (Sol fixes: items with a cross-file block)
            sub = [i for i in ids if all(i in v for v in partial.values())]
            pc = {"two-fold pick": use, **partial}
            out.append(f"\nOn the {len(sub)} items covered by {', '.join(partial)}, change vs plain:\n")
            out.append("| bucket | n | metric | plain | " + " | ".join(pc) + " |\n|---|---|---|---|" + "---|" * len(pc))
            for bk in ("ctx", "infile", "absent", "all"):
                s_ = [i for i in sub if bk == "all" or bucket(plain[i]) == bk]
                for mname, f in (("first-id", fi), ("ES", es)):
                    if s_:
                        base = sum(f(plain, i) for i in s_) / len(s_)
                        cells = [ci([f(v, i) - f(plain, i) for i in s_]) for v in pc.values()]
                        out.append(f"| {bk} | {len(s_)} | {mname} | {base:.1f} | " + " | ".join(cells) + " |")
        if trie:   # secondary, flagged: teacher-forced prefix with the same rule (gold tokens as context)
            out.append("\nSecondary (teacher-forced prefix metric; the rule sees gold tokens as context, so it is not "
                       "what generation sees), change vs plain teacher-forced:\n")
            out.append("| bucket | n | plain | " + " | ".join(arms) + " |\n|---|---|---|" + "---|" * len(arms))
            for bk in ("ctx", "infile", "absent", "all"):
                s_ = [i for i in ids if (bk == "all" or bucket(plain[i]) == bk) and plain[i].get("prefix") is not None
                      and all(v[i].get("prefix") is not None for v in arms.values())]
                if s_:
                    base = 100 * sum(plain[i]["prefix"] for i in s_) / len(s_)
                    cells = [ci([100 * (int(v[i]["prefix"]) - int(plain[i]["prefix"])) for i in s_]) for v in arms.values()]
                    out.append(f"| {bk} | {len(s_)} | {base:.1f} | " + " | ".join(cells) + " |")
        out.append("")
    p = os.path.join(R, f"{a.kind}_{a.tags.replace(',', '_')}.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
