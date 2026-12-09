"""Metrics and tables for the unmodified benchmarks (bench_eval.py outputs).

CrossCodeEval metrics follow the official scripts/eval_metric.py + eval_utils.py:
  prediction = first complete Python statement (tree-sitter: prompt + completion[:i+1] parses and the next char is a
  newline), comments removed; EM = same list of stripped non-empty lines; ES = fuzzywuzzy fuzz.ratio on stripped
  strings (pure-python SequenceMatcher, as with the official requirements); identifier EM / F1 over the set of
  identifiers (regex \\w+, Python keywords removed, string literals removed).
RepoBench metrics follow evaluation/metrics.py: prediction = first non-comment line; EM = pred.split() == gt.split();
  ES = fuzz.ratio(pred, gt).
Plus our teacher-forced identifier metrics (full / prefix) and distance buckets. Writes sol_gpu/results/benchmarks/bench_tables.md.
"""
import json
import keyword
import math
import os
import random
import re
import warnings

warnings.filterwarnings("ignore")
from fuzzywuzzy import fuzz  # noqa: E402
from tree_sitter import Language, Parser  # noqa: E402

# paths: Sol defaults; the TPU VM sets BENCH_RESULTS / CCEVAL_PY / BENCH_TABLES / BENCH_SUFFIX (see tpu/env_tpu.sh)
R = os.environ.get("BENCH_RESULTS", os.path.expanduser("~") + "/project/results/bench")
CC = os.environ.get("CCEVAL_PY", os.path.expandvars("/scratch/$USER") + "/cs239/data/cceval/extracted/python/line_completion.jsonl")
OUT_MD = os.environ.get("BENCH_TABLES", os.path.expanduser("~") + "/project/sol_gpu/results/benchmarks/bench_tables.md")
SFX = os.environ.get("BENCH_SUFFIX", "")   # e.g. "_full": reads {tag}_{bench}_{setting}_full.jsonl
GROUPS = [("m-a-p 1.3B (same 100B FineWeb-Edu tokens)", [("transformer", "Transformer"), ("gla", "GLA"),
            ("deltanet", "DeltaNet"), ("gdn", "GDN"), ("gdn_h3", "GDN hybrid 3-1"), ("gdn_h6", "GDN hybrid 6-1"),
            ("gdn_h12", "GDN hybrid 12-1"), ("gdn_h24", "GDN hybrid 24-1")]),
          ("NVIDIA 8B (same 3.5T tokens incl. code)", [("nv_transformer", "Transformer 8B"), ("nv_mamba2", "Mamba-2 8B"),
            ("nv_hybrid", "Mamba-2-Hybrid 8B")])]
try:  # Sol: tree_sitter < 0.22 with the parser built by cceval's build_ts_lib.py
    L = Language(os.path.abspath(os.path.expandvars("/scratch/$USER") + "/cs239/data/cceval/ts/python-lang-parser.so"), "python")
    PARSER = Parser(); PARSER.set_language(L)
except Exception:  # elsewhere: tree_sitter >= 0.22 + the tree-sitter-python wheel (same grammar family)
    import tree_sitter_python
    PARSER = Parser(Language(tree_sitter_python.language()))
KW = set(keyword.kwlist)
STR = r'"([^"\\]*(\\.[^"\\]*)*)"|\'([^\'\\]*(\\.[^\'\\]*)*)\''


def has_error(node):
    if node.type == "ERROR" or node.is_missing:
        return True
    return any(has_error(c) for c in node.children)


def one_statement(prompt, completion):
    for i in range(len(completion)):
        if i + 1 < len(completion) and completion[i + 1] == "\n":
            tree = PARSER.parse(bytes(prompt + completion[: i + 1], "utf8"))
            if not has_error(tree.root_node):
                return completion[: i + 1].rstrip()
    return completion


def rm_comments(s):
    return re.sub(r"//.*", "", re.sub(r"#.*", "", s))


def idents(s):
    return [t for t in re.findall(r"\w+", re.sub(STR, "", s)) if re.match(r"[_a-zA-Z][_a-zA-Z0-9]*", t) and t not in KW]


def first_line_not_comment(code):
    code = code.lstrip("\n"); lines = code.split("\n"); inml = False
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if not inml and (s.startswith('"""') or s.startswith("'''")):
            inml = True; continue
        if inml and (s.endswith('"""') or s.endswith("'''")):
            inml = False; continue
        if inml or s.startswith("#"):
            continue
        return line
    return lines[0]


def load(path):
    rows = {}
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                break
            rows[r["id"]] = r
    return rows


_PROMPTS = None


def cc_prompts():
    global _PROMPTS
    if _PROMPTS is None:
        _PROMPTS = {json.loads(l)["metadata"]["task_id"]: json.loads(l)["prompt"] for l in open(CC)}
    return _PROMPTS


def score_rows(rows, bench):
    for r in rows.values():
        if "pred" not in r or "em" in r:
            continue
        if bench == "cceval":
            p = rm_comments(one_statement(cc_prompts()[r["id"]], r["pred"]))
            g = rm_comments(r["gt"])
            r["em"] = [l.strip() for l in p.split("\n") if l.strip()] == [l.strip() for l in g.split("\n") if l.strip()]
            r["es"] = fuzz.ratio(p.strip(), g.strip())
            pi, gi = set(idents(p)), set(idents(g))
            r["id_em"] = idents(p) == idents(g)
            tp = len(pi & gi); r["id_f1"] = 0.0 if not (pi or gi) else (2 * tp / (len(pi) + len(gi)) if (pi or gi) else 1.0)
        else:
            p = first_line_not_comment(r["pred"])
            r["em"] = p.split() == r["gt"].split()
            r["es"] = fuzz.ratio(p, r["gt"])
    return rows


def mean(v):
    v = [x for x in v if x is not None]
    return 100 * sum(v) / len(v) if v else float("nan")


def boot_diff(a, b, ids, key, n=1000, seed=0):
    """paired bootstrap 95% CI of mean(a)-mean(b) over ids (values in points)."""
    rng = random.Random(seed); ids = list(ids)
    vals = []
    for _ in range(n):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        vals.append(mean([float(a[i][key]) for i in s]) - mean([float(b[i][key]) for i in s]))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def table(bench, setting_pairs, lines):
    P = lines.append
    for gname, models in GROUPS:
        data = {}
        for t, lab in models:
            c = score_rows(load(f"{R}/{t}_{bench}_ctx{SFX}.jsonl"), bench)
            nc = score_rows(load(f"{R}/{t}_{bench}_noctx{SFX}.jsonl"), bench)
            if c:
                data[t] = (lab, c, nc)
        if not data:
            continue
        common = set.intersection(*[set(c) for _, c, _ in data.values()])
        common_nc = set.intersection(*[set(nc) for _, _, nc in data.values() if nc]) if all(nc for _, _, nc in data.values()) else set()
        P(f"### {bench} — {gname}: {len(common)} examples with context (same for every model)\n")
        hdr = "| model | EM | ES |" + (" ID-EM | ID-F1 |" if bench == "cceval" else "") + \
            " name, full | name, prefix (first token given) | no-ctx EM | no-ctx ES | no-ctx name full |"
        P(hdr); P("|" + "---|" * (hdr.count("|") - 1))
        for t, (lab, c, nc) in data.items():
            ids = [i for i in common if "pred" in c[i]]
            es_txt = f"{mean([c[i]['es']/100 for i in ids]):.1f}"
            if t != models[0][0] and models[0][0] in data:
                rc0 = data[models[0][0]][1]
                jj = [i for i in ids if "es" in rc0.get(i, {})]
                for i in jj:
                    c[i]["es01"] = c[i]["es"] / 100; rc0[i]["es01"] = rc0[i]["es"] / 100
                lo_, hi_ = boot_diff(c, rc0, jj, "es01", n=500)
                es_txt += f" ({mean([c[i]['es01'] for i in jj]) - mean([rc0[i]['es01'] for i in jj]):+.1f} [{lo_:+.1f}, {hi_:+.1f}])"
            row = f"| {lab} | {mean([c[i]['em'] for i in ids]):.1f} | {es_txt} |"
            if bench == "cceval":
                row += f" {mean([c[i]['id_em'] for i in ids]):.1f} | {mean([c[i]['id_f1'] for i in ids]):.1f} |"
            tf = [i for i in common if "full" in c[i]]
            pf = [i for i in tf if c[i].get("prefix") is not None]
            row += f" {mean([c[i]['full'] for i in tf]):.1f} | {mean([c[i]['prefix'] for i in pf]):.1f} (n={len(pf)}) |"
            ncid = [i for i in common_nc if "pred" in nc.get(i, {})]
            row += (f" {mean([nc[i]['em'] for i in ncid]):.1f} | {mean([nc[i]['es']/100 for i in ncid]):.1f} |"
                    f" {mean([nc[i].get('full') for i in ncid]):.1f} |" if ncid else " – | – | – |")
            P(row)
        P("")
        # gap vs the group's Transformer, bucketed by natural distance (last earlier mention of the name -> call)
        ref = models[0][0]
        if ref not in data:
            continue
        rc = data[ref][1]
        buckets = [("name not in the prompt", None, None), ("< 256 tokens", 0, 256), ("256–1023", 256, 1024),
                   ("≥ 1024", 1024, 10 ** 9)]
        P(f"Name copying (prefix metric, first token given) by distance from the last earlier mention of the name to the "
          f"call; difference vs {data[ref][0]} with paired bootstrap 95% CI:\n")
        P("| model | " + " | ".join(b[0] for b in buckets) + " |")
        P("|---|" + "---|" * len(buckets))
        for t, (lab, c, nc) in data.items():
            cells = []
            for bname, lo, hi in buckets:
                ids = [i for i in common if c[i].get("prefix") is not None and rc[i].get("prefix") is not None and
                       ((c[i].get("d_last") is None) if lo is None else (c[i].get("d_last") is not None and lo <= c[i]["d_last"] < hi))]
                if not ids:
                    cells.append("–"); continue
                acc = mean([c[i]["prefix"] for i in ids])
                if t == ref:
                    cells.append(f"{acc:.1f} (n={len(ids)})")
                else:
                    d = acc - mean([rc[i]["prefix"] for i in ids]); lo_, hi_ = boot_diff(c, rc, ids, "prefix")
                    cells.append(f"{acc:.1f} ({d:+.1f} [{lo_:+.1f}, {hi_:+.1f}])")
            P(f"| {lab} | " + " | ".join(cells) + " |")
        P("")
        # same for EM of the whole line
        P(f"Line exact match by the same distance buckets (difference vs {data[ref][0]}):\n")
        P("| model | " + " | ".join(b[0] for b in buckets) + " |")
        P("|---|" + "---|" * len(buckets))
        for t, (lab, c, nc) in data.items():
            cells = []
            for bname, lo, hi in buckets:
                ids = [i for i in common if "em" in c[i] and "em" in rc[i] and
                       ((c[i].get("d_last") is None) if lo is None else (c[i].get("d_last") is not None and lo <= c[i]["d_last"] < hi))]
                if not ids:
                    cells.append("–"); continue
                acc = mean([c[i]["em"] for i in ids])
                cells.append(f"{acc:.1f}" if t == ref else f"{acc:.1f} ({acc - mean([rc[i]['em'] for i in ids]):+.1f})")
            P(f"| {lab} | " + " | ".join(cells) + " |")
        P("")


def main():
    lines = ["# Unmodified benchmarks\n"]
    table("cceval", None, lines)
    table("repobench", None, lines)
    open(OUT_MD, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
