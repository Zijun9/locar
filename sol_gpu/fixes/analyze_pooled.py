"""Pooled two-fold estimate: test half scored with dev-half picks (*_devpick) and dev half with test-half picks
(*_testpick); refresh-revert, CAD name-only, combo vs plain and pairwise, paired 95% CI. Writes sol_gpu/results/fixes/bench_fix_pooled.md."""
import os
import random
import re

from bench_metrics import load, score_rows

F = os.path.expanduser("~") + "/project/results/bench_fix"
B = os.path.expanduser("~") + "/project/results/bench"
SRC = {  # model: {half: (refresh, combo, cad)}
    "gdn": {"test": ("gdn_refreshgenrev_b0.1_devpick", "gdn_refreshgenrevcad0.25_b0.1_devpick", "gdn_cadgenname_a0.25"),
            "dev": ("gdn_refreshgenrev_b0.3_testpick", "gdn_refreshgenrevcad0.5_b0.3_testpick", "gdn_cadgenname_a0.5_testpick")},
    "gla": {"test": ("gla_refreshgenrev_b0.3_devpick", "gla_refreshgenrevcad0.5_b0.3_devpick", "gla_cadgenname_a0.5"),
            "dev": ("gla_refreshgenrev_b0.4_testpick", "gla_refreshgenrevcad0.25_b0.4_testpick", "gla_cadgenname_a0.25_testpick")},
    "deltanet": {"test": ("deltanet_refreshgenrev_b0.25_devpick", "deltanet_refreshgenrevcad0.5_b0.25_devpick", "deltanet_cadgenname_a0.5"),
                 "dev": ("deltanet_refreshgenrev_b0.4_testpick", "deltanet_refreshgenrevcad0.5_b0.4_testpick", "deltanet_cadgenname_a0.5")},
}


def ci(d, n=2000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(n):
        s = [d[rng.randrange(len(d))] for _ in d]; v.append(sum(s) / len(s))
    v.sort(); return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def cell(d):
    lo, hi = ci(d); return f"{sum(d)/len(d):+.1f} [{lo:+.1f}, {hi:+.1f}]"


def first(p, name):
    m = re.match(r"\s*(\w+)", p)
    return 100.0 * (m is not None and m.group(1) == name)


def bucket(r):
    return "infile" if r.get("name_in_infile") else ("ctx" if r.get("name_in_ctx") else "absent")


def main():
    halves = {"test": {l.strip() for l in open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/cad_test_ids.txt")}, "dev": {l.strip() for l in open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/cad_dev_ids.txt")}}
    L = ["## Pooled two-fold estimate (each half scored with picks from the other half)\n",
         "Change vs plain greedy [paired 95% CI]. CAD = name-only trigger.\n",
         "| model | bucket | n | metric | refresh | CAD | combo | combo − CAD | combo − refresh | refresh − CAD |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t, src in SRC.items():
        pl = score_rows(load(f"{B}/{t}_cceval_ctx.jsonl"), "cceval")
        R = {"refresh": {}, "combo": {}, "cad": {}}
        for h, (rf, cb, cd) in src.items():
            for k, f in (("refresh", rf), ("combo", cb), ("cad", cd)):
                rows = score_rows(load(f"{F}/{f}.jsonl"), "cceval")
                R[k].update({i: rows[i] for i in halves[h] if i in rows})
        ids = [i for i in R["refresh"] if i in R["combo"] and i in R["cad"] and i in pl]
        for bk in ("ctx", "infile", "absent", "all"):
            s = [i for i in ids if bk == "all" or bucket(pl[i]) == bk]
            for mname, f in (("ES", lambda r, i: r[i]["es"]), ("first-id", lambda r, i: first(r[i]["pred"], pl[i]["name"]))):
                v = {k: [f(R[k], i) - f(pl, i) for i in s] for k in R}
                pair = lambda a, b: cell([x - y for x, y in zip(v[a], v[b])])
                L.append(f"| {t} | {bk} | {len(s)} | {mname} | {cell(v['refresh'])} | {cell(v['cad'])} | {cell(v['combo'])} | "
                         f"{pair('combo', 'cad')} | {pair('combo', 'refresh')} | {pair('refresh', 'cad')} |")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/fixes/bench_fix_pooled.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
