"""Qualitative read of the Long Code Arena cross-file-only items (results_tpu/lca_ids/xfile.txt: the name is only in
the cross-file block): what each model writes instead of the name, and where it loses it. CPU; reads the tf_eval rows
($RESULTS/bench/{tag}_cceval_lca_{ctx,noctx}{_full,_xfile}.jsonl) and rebuilds each prompt as tf_eval saw it
(bench_eval.cceval_items, m-a-p tokenizer, 2048 tokens, block <= 512).

1. First identifier of the greedy generation (`pred`): the name, a prefix of it (stops early), a longer name, a keyword
   (starts another statement), another def/class name of the block, another name of the block, a name of the file, a
   name in neither, no identifier. "Similar" (wrong answers only): same first 4 characters or difflib ratio >= 0.7.
2. Prefix metric (rest of the name given its first token, teacher-forced) by distance from the last mention to the
   call, by the position of the name's chunk in the block, by name length in tokens, by split.
3. Block on vs off (models with both runs), on the first identifier of the generation.
4. Examples: items whose name the Transformer generates and GDN does not, md5-ordered within each category.
  python tpu/qual_lca.py      -> $RESULTS/qual_lca.md
"""
import difflib
import hashlib
import json
import keyword
import os
import re
from collections import Counter

import bench_eval
from bench_eval import word_re

RES = os.environ.get("RESULTS", "results_tpu")
MODELS = [("transformer", "Transformer"), ("gla", "GLA"), ("deltanet", "DeltaNet"), ("gdn", "GDN"),
          ("gdn_h3", "GDN 3-1"), ("gdn_h6", "GDN 6-1"), ("gdn_h12", "GDN 12-1"), ("gdn_h24", "GDN 24-1")]
CATS = ["the name", "prefix of the name", "longer name", "keyword", "other def in block", "other block name",
        "name from the file", "name in neither", "no identifier"]
IDENT = re.compile(r"[A-Za-z_]\w*")
HEAD = re.compile(r"^# (Here are some relevant code fragments|the below code fragment is found in)")


def load(tag, setting):
    d = {}
    for s in ("_full", "_xfile"):
        p = os.path.join(RES, "bench", f"{tag}_cceval_lca_{setting}{s}.jsonl")
        if os.path.exists(p):
            for l in open(p):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                d[r["id"]] = r
    return d


def first_ident(pred):
    m = IDENT.match(pred.lstrip()) if pred is not None else None
    return m.group(0) if m else None


def block_code(block):
    return "\n".join(l[2:] if l.startswith("# ") else l for l in block.split("\n") if not HEAD.match(l))


def category(p, it):
    name = it["name"]
    if p is None:
        return "no identifier"
    if p == name:
        return "the name"
    if keyword.iskeyword(p):
        return "keyword"
    if name.startswith(p):
        return "prefix of the name"
    if p.startswith(name):
        return "longer name"
    if p in it["defs"]:
        return "other def in block"
    in_block, in_file = bool(word_re(p).search(it["code"])), bool(word_re(p).search(it["infile"]))
    if in_file:
        return "name from the file"
    if in_block:
        return "other block name"
    return "name in neither"


def match_kind(infile, code, name):
    """Does the text before the name in the file also precede the name in the block (whitespace ignored)?
    line: the whole cursor line so far (3+ characters); receiver: only the dotted expression right before the name."""
    flat = re.sub(r"\s+", "", code)
    last = re.sub(r"\s+", "", infile.split("\n")[-1])
    if len(last) >= 3 and last + name in flat:
        return "same line start in the block"
    recv = re.search(r"[\w.]*$", last).group(0)
    if recv and recv + name in flat:
        return "same receiver only"
    return "neither"


def similar(p, name):
    return p is not None and p != name and (p[:4] == name[:4] or difflib.SequenceMatcher(None, p, name).ratio() >= 0.7)


def pct(a, b):
    return f"{100 * a / b:.1f}" if b else "–"


def main():
    from transformers import AutoTokenizer
    bench_eval.CCEVAL = os.path.join(os.environ.get("CCEVAL_DIR", os.path.expanduser("~/data/cceval/extracted")), "lca")
    xids = {l.strip() for l in open(os.path.join(RES, "lca_ids", "xfile.txt")) if l.strip()}
    tok = AutoTokenizer.from_pretrained("m-a-p/transformer_1.3B_baseline")
    items = {}
    for it in bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25", comment="#"):
        if it["id"] not in xids:
            continue
        block, infile = it["text"][: it["ctx_len"]], it["text"][it["ctx_len"]:]
        code = block_code(block)
        w = word_re(it["name"])
        holders = [k for k, (a, b) in enumerate(it["chunks"]) if w.search(it["text"][a:b])]
        items[it["id"]] = dict(name=it["name"], gt=it["gt"], code=code, infile=infile,
                               defs=set(re.findall(r"\b(?:def|class)\s+([A-Za-z_]\w*)", code)),
                               from_end=len(it["chunks"]) - 1 - holders[-1] if holders else None,
                               split=it["id"].split("_")[1], block_line=next(
                                   (l.strip() for l in code.split("\n") if w.search(l)), ""),
                               file_tail=[l for l in infile.rstrip().split("\n") if l.strip()][-2:],
                               match=match_kind(infile, code, it["name"]), ends_space=infile[-1:] in (" ", "\t"))
    ctx = {t: load(t, "ctx") for t, _ in MODELS}
    noctx = {t: load(t, "noctx") for t, _ in MODELS}
    have = [(t, n) for t, n in MODELS if len(ctx[t]) and all(i in ctx[t] for i in items)]
    out = [f"# Long Code Arena, cross-file-only names (n={len(items)}): what the models write instead\n",
           "Generated by tpu/qual_lca.py. Greedy generation with the cross-file block; first identifier of the "
           "generation. Rows: models with all items scored.\n"]

    # 1. categories
    out.append("## 1. First identifier of the generation (% of items)\n")
    out.append("| model | " + " | ".join(CATS) + " | similar, % of wrong |")
    out.append("|---|" + "---|" * (len(CATS) + 1))
    cat = {}
    for t, n in have:
        cat[t] = {i: category(first_ident(ctx[t][i].get("pred")), items[i]) for i in items}
        c = Counter(cat[t].values())
        wrong = [i for i in items if cat[t][i] != "the name"]
        sim = sum(similar(first_ident(ctx[t][i].get("pred")), items[i]["name"]) for i in wrong)
        out.append(f"| {n} | " + " | ".join(pct(c[k], len(items)) for k in CATS) + f" | {pct(sim, len(wrong))} |")
    sp = [i for i in items if items[i]["ends_space"]]
    out.append(f"\n{len(sp)} prompts end in a space or tab (the name must start without its usual leading space); "
               "no identifier there / elsewhere: " + "; ".join(
                   f"{n} {pct(sum(cat[t][i] == 'no identifier' for i in sp), len(sp))} / "
                   f"{pct(sum(cat[t][i] == 'no identifier' for i in items if i not in sp), len(items) - len(sp))}"
                   for t, n in have[:4]) + ". The prefix metric (section 2) is not affected: the first token is given.")
    tr_ok = [i for i in items if cat["transformer"][i] == "the name"]
    out.append(f"\nSame, only the {len(tr_ok)} items whose name the Transformer generates:\n")
    out.append("| model | " + " | ".join(CATS) + " | similar, % of wrong |")
    out.append("|---|" + "---|" * (len(CATS) + 1))
    for t, n in have[1:]:
        c = Counter(cat[t][i] for i in tr_ok)
        wrong = [i for i in tr_ok if cat[t][i] != "the name"]
        sim = sum(similar(first_ident(ctx[t][i].get("pred")), items[i]["name"]) for i in wrong)
        out.append(f"| {n} | " + " | ".join(pct(c[k], len(tr_ok)) for k in CATS) + f" | {pct(sim, len(wrong))} |")

    # 2. prefix metric by factor
    def pref(t, ids):
        v = [ctx[t][i]["prefix"] for i in ids if ctx[t][i].get("prefix") is not None]
        return f"{pct(sum(v), len(v))}" if v else "–"
    facs = {
        "distance last mention -> call (tokens)": lambda i: (lambda d: None if d is None else "<= 512" if d <= 512 else
                                                              "513-1024" if d <= 1024 else "1025-1536" if d <= 1536
                                                              else "> 1536")(ctx["transformer"][i].get("d_last")),
        "chunk holding the name (from the end of the block)": lambda i: (lambda k: None if k is None else
                                                                          "last" if k == 0 else "second to last"
                                                                          if k == 1 else "third to last or earlier")(
                                                                              items[i]["from_end"]),
        "name length (tokens)": lambda i: (lambda k: None if k is None else str(k) if k < 4 else "4+")(
            ctx["transformer"][i].get("name_ntok")),
        "the file's text before the name, in the block": lambda i: items[i]["match"],
        "split": lambda i: {"small": "small+medium", "medium": "small+medium"}.get(items[i]["split"], items[i]["split"]),
    }
    order = {"distance last mention -> call (tokens)": ["<= 512", "513-1024", "1025-1536", "> 1536"],
             "chunk holding the name (from the end of the block)": ["last", "second to last", "third to last or earlier"],
             "name length (tokens)": ["2", "3", "4+"],
             "the file's text before the name, in the block": ["same line start in the block", "same receiver only",
                                                               "neither"], "split": ["small+medium", "large", "huge"]}
    out.append("\n## 2. Prefix metric by item property (%)\n")
    for f, fn in facs.items():
        out.append(f"**{f}**\n")
        out.append("| bin | n | " + " | ".join(n for _, n in have) + " |")
        out.append("|---|---|" + "---|" * len(have))
        for b in order[f]:
            ids = [i for i in items if fn(i) == b]
            out.append(f"| {b} | {len(ids)} | " + " | ".join(pref(t, ids) for t, _ in have) + " |")
        out.append("")

    # 3. block on vs off
    both = [(t, n) for t, n in have if all(i in noctx[t] for i in items)]
    out.append("## 3. With vs without the block (first identifier of the generation)\n")
    out.append("| model | name, with block | name, without | rescued by the block | lost with the block | "
               "wrong with block: same identifier as without |")
    out.append("|---|---|---|---|---|---|")
    for t, n in both:
        on = {i: first_ident(ctx[t][i].get("pred")) for i in items}
        off = {i: first_ident(noctx[t][i].get("pred")) for i in items}
        ok_on = {i for i in items if on[i] == items[i]["name"]}
        ok_off = {i for i in items if off[i] == items[i]["name"]}
        wrong = [i for i in items if i not in ok_on]
        same = sum(on[i] == off[i] for i in wrong)
        out.append(f"| {n} | {pct(len(ok_on), len(items))} | {pct(len(ok_off), len(items))} | "
                   f"{pct(len(ok_on - ok_off), len(items))} | {pct(len(ok_off - ok_on), len(items))} | "
                   f"{pct(same, len(wrong))} |")

    # 4. examples
    out.append("\n## 4. Examples: the Transformer generates the name, GDN does not\n")
    md5 = lambda i: hashlib.md5(i.encode()).hexdigest()
    show = [t for t in ("transformer", "gla", "deltanet", "gdn", "gdn_h24") if t in dict(have)]
    for k in CATS[1:]:
        ids = sorted([i for i in tr_ok if cat["gdn"][i] == k], key=md5)
        if not ids:
            continue
        out.append(f"### GDN: {k} ({len(ids)} items)\n")
        for i in ids[:3]:
            it = items[i]
            out.append(f"- `{i}` name `{it['name']}`; gold line `{it['gt'].split(chr(10))[0][:90]}`")
            out.append(f"  - block: `{it['block_line'][:110]}`")
            out.append(f"  - file, last lines: " + " / ".join(f"`{l.strip()[:70]}`" for l in it["file_tail"]))
            for t in show:
                out.append(f"  - {dict(MODELS)[t]}: `{(ctx[t][i].get('pred') or '').strip().split(chr(10))[0][:90]}`")
        out.append("")
    p = os.path.join(RES, "qual_lca.md")
    open(p, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"-> {p}")


if __name__ == "__main__":
    main()
