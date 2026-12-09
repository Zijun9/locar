"""B3 protection sweep analysis (tf_eval --protect, CrossCodeEval Python, prefix metric, official prompt layout).

For each model: each kept fraction s in {0, 0.25, 0.5} vs the official run (s = 1), and s picked by strict two-fold
(pick on one half by accuracy over all scored items, report on the other, pool). By bucket (xfile / infile / none)
and net over all scored items, paired bootstrap 95% CIs.   python tpu/analyze_b3.py  ->  $RESULTS/b3.md
"""
import hashlib
import json
import os
import random

R = os.environ.get("RESULTS", "results_tpu")
CFG = {"gdn": "beta x s on newline / keyword / whitespace tokens after the cross-file block, layers 10,17,18,20,21",
       "deltanet": "beta x s on newline / keyword / whitespace tokens, layers 13-18",
       "gla": "decay (gk) x s on newline / comment-mark tokens, layers 12,13,17,19,20,21"}
SS = ["0", "0.25", "0.5"]


def load(tag, sfx):
    p = os.path.join(R, "bench", f"{tag}_cceval_ctx{sfx}.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def bucket(r):
    if r.get("prefix") is None:
        return None
    if r["name_in_ctx"] and not r["name_in_infile"]:
        return "xfile" if r["name_ntok"] >= 2 else "other"
    return "infile" if r["name_in_infile"] else "none"


def ci(vals, n=2000, seed=0):
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return f"{100 * sum(vals) / len(vals):+.1f} [{100 * bs[int(0.025 * n)]:+.1f}, {100 * bs[int(0.975 * n) - 1]:+.1f}]"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="", choices=["", "erase"],
                    help="'' = B3 (beta x s: erase and the token's write); erase = B3 v2 (only the erase term scaled)")
    a = ap.parse_args()
    out = [f"# B3{' v2 (erase term only)' if a.variant else ''}: protecting the key layers on chosen tokens "
           f"(teacher-forced, CrossCodeEval Python)\n"]
    for tag, desc in CFG.items():
        if a.variant and tag == "gla":
            continue
        off = load(tag, "_full")
        runs = {s: load(tag, f"_protect{a.variant}{s}") for s in SS}
        if not off or not all(runs.values()):
            out.append(f"## {tag}: not finished\n"); continue
        ids = [i for i in off if bucket(off[i]) in ("xfile", "infile", "none") and
               all(runs[s].get(i, {}).get("prefix") is not None for s in SS)]
        half = {i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in ids}
        opts = {"1": off, **runs}
        pick, use = {}, {}
        for fold in (0, 1):
            dev = [i for i in ids if half[i] == fold]
            best = max(opts, key=lambda s: sum(int(opts[s][i]["prefix"]) for i in dev))
            pick[fold] = best
            for i in ids:
                if half[i] != fold:
                    use[i] = opts[best][i]["prefix"]
        out.append(f"## {tag} (n={len(ids)}): {desc}; two-fold picked s = {pick[0]} / {pick[1]}\n")
        out.append("| bucket | n | official | " + " | ".join(f"s={s}" for s in SS) + " | two-fold |\n|---|---|---|" +
                   "---|" * (len(SS) + 1))
        for b in ("xfile", "infile", "none", "all"):
            bi = [i for i in ids if b == "all" or bucket(off[i]) == b]
            o = 100 * sum(off[i]["prefix"] for i in bi) / len(bi)
            cells = [ci([int(runs[s][i]["prefix"]) - int(off[i]["prefix"]) for i in bi]) for s in SS]
            cells.append(ci([int(use[i]) - int(off[i]["prefix"]) for i in bi]))
            out.append(f"| {b} | {len(bi)} | {o:.1f} | " + " | ".join(cells) + " |")
        out.append("")
    p = os.path.join(R, f"b3{a.variant}.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
