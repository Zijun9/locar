"""Long Code Arena in the CrossCodeEval format (build_lca_cceval.py; runs with --lang lca): name copying by where the
name is, the m-a-p group against its Transformer, and the cache read-out against the same-path plain.

Buckets as analyze_buckets.py, from each item's prompt: xfile = name only in the cross-file block (2+ name tokens),
infile = name in the in-file part, none = name not in the prompt. Metric: prefix (rest of the name given its first
token, teacher-forced). Rows of the _full runs (all items) and the _xfile runs (tf_eval --subset xfile) are pooled;
a model is compared with the Transformer on the items both have.
95% CIs: paired bootstrap over items; for the xfile gap also over repositories, because items of one repository are
not independent (the repository of an item is read from $CCEVAL_DIR/lca/line_completion.jsonl).
Read-out table: first identifier of the generation equals the name (fix_eval rows), change vs the same code path with
the gate closed (tau 2), as analyze_java_p1.py (DeltaNet: both Sol picks, md5 split).
  python tpu/analyze_lca.py      -> $RESULTS/buckets_lca.md
"""
import hashlib
import json
import os
import random
import re

from analyze_buckets import GROUPS, bucket, ci, fmt

RES = os.environ.get("RESULTS", "results_tpu")
LCA = os.path.join(os.environ.get("CCEVAL_DIR", os.path.expanduser("~/data/cceval/extracted")), "lca",
                   "line_completion.jsonl")
BUCKETS = ("xfile", "infile", "none")


def load(*paths):
    d = {}
    for p in paths:
        if os.path.exists(p):
            for l in open(p):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                d[r["id"]] = r
    return d


def runs(tag, setting):
    return load(*[os.path.join(RES, "bench", f"{tag}_cceval_lca_{setting}{s}.jsonl") for s in ("_full", "_xfile")])


def cluster_ci(a, b, ids, repo, n=2000, seed=0):
    """Mean prefix difference a - b in points and a 95% CI from resampling repositories."""
    by = {}
    for i in ids:
        by.setdefault(repo.get(i, i), []).append(int(a[i]["prefix"]) - int(b[i]["prefix"]))
    groups, rng, bs = list(by.values()), random.Random(seed), []
    for _ in range(n):
        s = [rng.choice(groups) for _ in groups]
        bs.append(sum(map(sum, s)) / sum(map(len, s)))
    bs.sort()
    d = [x for g in groups for x in g]
    return 100 * sum(d) / len(d), 100 * bs[int(0.025 * n)], 100 * bs[int(0.975 * n) - 1], len(groups)


def first_id(pred, name):
    m = re.match(r"\s*(\w+)", pred or "")
    return 100.0 * (m is not None and m.group(1) == name)


def diff_ci3(d, n=2000, seed=0):
    rng = random.Random(seed)
    v = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), v[int(0.025 * n)], v[int(0.975 * n) - 1]


def diff_ci(d, n=2000, seed=0):
    return "{:+.1f} [{:+.1f}, {:+.1f}]".format(*diff_ci3(d, n, seed))


def main():
    models, ref = GROUPS["map"], GROUPS["map"][0][0]
    ctx = {t: runs(t, "ctx") for t, _ in models}
    ctx = {t: v for t, v in ctx.items() if v}
    out = ["# Long Code Arena (CrossCodeEval format): name copying by bucket, m-a-p 1.3B group\n"]
    p = os.path.join(RES, "buckets_lca.md")
    if ref not in ctx:
        out.append("Not finished: the Transformer run with the cross-file block is missing.")
        open(p, "w").write("\n".join(out) + "\n")
        print("\n".join(out))
        return
    base = ctx[ref]
    B = {b: [i for i, r in base.items() if bucket(r) == b] for b in BUCKETS}
    repo, sp = {}, set()   # sp: prompts ending in a space or tab (the generation must start the name without its space)
    if os.path.exists(LCA):
        for l in open(LCA):
            r = json.loads(l)
            m = r["metadata"]
            repo[m["task_id"]] = m["repository"]
            if r["prompt"][-1:] in (" ", "\t"):
                sp.add(m["task_id"])

    def have(t, b, rows=None):
        rows = ctx[t] if rows is None else rows
        return [i for i in B[b] if i in rows and rows[i].get("prefix") is not None]

    acc = lambda rows, ids: 100 * sum(rows[i]["prefix"] for i in ids) / len(ids)
    out.append("## Prefix metric by bucket (difference vs the Transformer on the same items, paired 95% CI over items)\n")
    out.append("| model | name only cross-file (n={}) | name in file (n={}) | name not in prompt (n={}) |".format(
        *[len(B[b]) for b in BUCKETS]) + "\n|---|---|---|---|")
    for t, lab in models:
        if t not in ctx:
            out.append(f"| {lab} | not finished | | |")
            continue
        cells = []
        for b in BUCKETS:
            ids = have(t, b)
            if not ids:
                cells.append("–")
            else:
                c = fmt(acc(ctx[t], ids), None if t == ref else ci(ctx[t], base, ids))
                cells.append(c + ("" if len(ids) == len(B[b]) else f" (n={len(ids)})"))
        out.append(f"| {lab} | " + " | ".join(cells) + " |")

    out.append("\n## Cross-file-only names: gap to the Transformer, CI over items and over repositories; no-context baseline\n")
    out.append("| model | n | repos | with block | gap, CI over items | gap, CI over repositories | without block |\n|---|---|---|---|---|---|---|")
    for t, lab in models:
        if t not in ctx:
            continue
        ids = have(t, "xfile")
        if not ids:
            continue
        no = runs(t, "noctx")
        nids = [i for i in ids if i in no and no[i].get("prefix") is not None]
        noc = f"{acc(no, nids):.1f}" + ("" if len(nids) == len(ids) else f" (n={len(nids)})") if nids else "–"
        if t == ref:
            out.append(f"| {lab} | {len(ids)} | {len({repo.get(i, i) for i in ids})} | {acc(ctx[t], ids):.1f} | | | {noc} |")
            continue
        a, c = ci(ctx[t], base, ids), cluster_ci(ctx[t], base, ids, repo)
        out.append(f"| {lab} | {len(ids)} | {c[3]} | {acc(ctx[t], ids):.1f} | {a[0]:+.1f} [{a[1]:+.1f}, {a[2]:+.1f}] | "
                   f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}] | {noc} |")

    h = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    # ES as the CrossCodeEval scoreboard (bench_metrics.score_rows "cceval": first statement, comments removed,
    # fuzz.ratio); prompts from the LCA file. Pass = xfile first-id CI low > 0 and all-item ES CI high >= 0.
    import bench_metrics as BM
    BM.CC = LCA

    def fx(t, s):
        d = load(os.path.join(RES, "bench_fix", f"{t}_vwbb_lca_{s}.jsonl"))
        return BM.score_rows(d, "cceval") if d else d
    for t, (ra, rb) in (("gdn", ("vwbb0.5", "vwbb0.5")), ("deltanet", ("vwbb0.5_pickA", "vwbb0.5_pickB"))):
        plain, A, Bx = fx(t, "plainpath"), fx(t, ra), fx(t, rb)
        if not (t in ctx and plain and A and Bx):
            out.append(f"\n## Cache read-out, {t}: not finished")
            continue
        ro = {i: (Bx[i] if h(i) == 0 else A[i]) for i in set(A) & set(Bx)}
        ids = [i for i in plain if i in ro and i in ctx[t] and ctx[t][i].get("name")]
        fi = lambda r, i: first_id(r[i].get("pred"), ctx[t][i]["name"])
        out.append(f"\n## Cache read-out, {t} (n={len(ids)}): first identifier, change vs the same-path plain\n")
        out.append("| bucket | n | plain | read-out − plain | plain ES | ES change |\n|---|---|---|---|---|---|")
        rows_ = [(b, [i for i in ids if b == "all" or bucket(ctx[t][i]) == b]) for b in BUCKETS + ("all",)]
        xf = rows_[0][1]
        rows_ += [("xfile, prompt ends in a space", [i for i in xf if i in sp]),
                  ("xfile, other prompts", [i for i in xf if i not in sp])]
        for b, s in rows_:
            if s:
                out.append(f"| {b} | {len(s)} | {sum(fi(plain, i) for i in s) / len(s):.1f} | "
                           f"{diff_ci([fi(ro, i) - fi(plain, i) for i in s])} | "
                           f"{sum(plain[i]['es'] for i in s) / len(s):.1f} | {diff_ci([ro[i]['es'] - plain[i]['es'] for i in s])} |")
        g = diff_ci3([fi(ro, i) - fi(plain, i) for i in xf])
        e = diff_ci3([ro[i]["es"] - plain[i]["es"] for i in ids])
        out.append(f"\nPass (scoreboard rule: xfile first-id CI low > 0 and all-item ES CI high >= 0): "
                   f"{'PASS' if g[1] > 0 and e[2] >= 0 else 'fail'}")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
