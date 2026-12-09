"""Build the cross-file name benchmark (xfile-names v1) from CrossCodeEval Python and RepoBench v1.1 Python.

Every item is one name that the model has to complete, where the name appears in the cross-file block of the prompt and
nowhere in the current file the model sees (names that the current file only imports are masked out of its import
lines). Items are labelled by what kind of name has to be completed (see README.md).

Usage:
  python benchmark/build.py --cceval_dir DATA/cceval/python --repobench_dir DATA/repobench \
      --tokenizer m-a-p/transformer_1.3B_baseline --out benchmark/data

Writes <out>/candidates.jsonl (all valid candidates) and <out>/xfile_names_v1.jsonl (the balanced benchmark), plus
<out>/stats.json. Only a tokenizer is needed (no model, no GPU).
"""
import argparse
import collections
import functools
import glob
import hashlib
import json
import os
import random
import re
import typing

import tree_sitter_python
from tree_sitter import Language, Parser
from transformers import AutoTokenizer

CATEGORIES = ["method_call", "attribute", "constant", "keyword_argument", "class_name", "function_call"]
PY_KW = {"False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
         "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
         "not", "or", "pass", "raise", "return", "try", "while", "with", "yield", "self", "cls", "match", "case"}
BUILTINS = set(dir(__builtins__)) if isinstance(__builtins__, dict) is False else set(__builtins__)
SKIP = PY_KW | BUILTINS | {"__init__", "super"}
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
IMPORT_LINE = re.compile(r"^\s*(from\s+\S+\s+import\b|import\s)")
PARSER = Parser(Language(tree_sitter_python.language()))


def word_re(name):
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")


# ----------------------------------------------------------------------------------------------------------------------
# prompts (same construction as lib/bench_eval.py: official CrossCodeEval / RepoBench formats)

def ntok(tok, s):
    return len(tok(s, add_special_tokens=False).input_ids)


def left_trunc(tok, s, n):
    ids = tok(s, add_special_tokens=False).input_ids
    return s if len(ids) <= n else tok.decode(ids[len(ids) - n:])


def cceval_sources(tok, cceval_dir, max_len):
    """official eval.py prompt: '# ...' comment block of rg1_bm25 chunks (<= 512 tokens) + left-truncated in-file prompt"""
    for l in open(os.path.join(cceval_dir, "line_completion_rg1_bm25.jsonl")):
        r = json.loads(l)
        if not r["crossfile_context"]["list"]:
            continue
        init = "# Here are some relevant code fragments from other files of the repo:\n\n"
        used, body, frags = ntok(tok, init), "", []
        for ch in r["crossfile_context"]["list"]:
            add = f"# the below code fragment is found in {ch['filename']}\n"
            add += "\n".join(f"# {cl}" for cl in ch["retrieved_chunk"].split("\n") if cl) + "\n\n"
            n = ntok(tok, add)
            if used + n > 512:
                break
            body += add; used += n
            frags.append("\n".join(cl for cl in ch["retrieved_chunk"].split("\n") if cl))
        if not body:
            continue
        block = init + body
        budget = max_len - 50 - ntok(tok, block) - 8
        infile = left_trunc(tok, r["prompt"], budget)
        line_start = infile.rfind("\n") + 1
        paths = [ch["filename"] for ch in r["crossfile_context"]["list"]] + [r["metadata"]["file"]]
        yield dict(source="cceval", cut="official", level="-", orig_id=r["metadata"]["task_id"],
                   repo=r["metadata"]["repository"], paths=paths,
                   block=block, frags=frags, infile=infile[:line_start], line_prefix=infile[line_start:],
                   line=infile[line_start:] + r["groundtruth"].split("\n")[0])


def repobench_sources(tok, repobench_dir, setting, levels, max_len, infile_cap, earlier_lines=True, max_earlier=6):
    """Official construct_prompt; cross-file lines dropped from the end until the prompt fits. For long levels the
    in-file part is left-truncated to infile_cap tokens first (the official prompt would not fit 2048 tokens otherwise).
    cut="official": the dataset's next line. cut="earlier_line": an earlier line of the same file, with the in-file part
    ending before it and the same cross-file snippets (only lines that use an identifier of the snippets)."""
    import pandas as pd
    fs = sorted(glob.glob(os.path.join(repobench_dir, f"{setting}-*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in fs])
    df = df[df.level.isin(levels)].reset_index(drop=True)
    max_tokens = max_len - 64
    for i, r in df.iterrows():
        head = f"# Repo Name: {r['repo_name']}\n"
        snippets = list(r["context"])
        cf_full = head + "".join(re.sub(r"\n{4,}", "\n\n", f"# Path: {s['path']}\n{s['snippet']}\n\n") for s in snippets)
        enc_cf = tok(cf_full, add_special_tokens=False, return_offsets_mapping=True)
        path_line = f"# Path: {r['file_path']}\n"
        paths = [s["path"] for s in snippets] + [r["file_path"]]
        imports = r["import_statement"]
        code = r["cropped_code"].rstrip() + "\n"
        block_idents = set(IDENT.findall(cf_full[len(head):]))

        cuts = [("official", code, r["next_line"])]
        if earlier_lines:
            lines = code.split("\n")
            pos = 0
            for ln in lines[:-1]:
                if ln.strip() and not IMPORT_LINE.match(ln) and set(IDENT.findall(ln)) & block_idents:
                    cuts.append(("earlier_line", code[:pos], ln))
                pos += len(ln) + 1
            if len(cuts) - 1 > max_earlier:
                rng = random.Random(f"{r['repo_name']}|{r['file_path']}|{i}")
                cuts = cuts[:1] + rng.sample(cuts[1:], max_earlier)

        for cut, body_code, line in cuts:
            body = re.sub(r"\n{4,}", "\n\n", f"{imports}\n{body_code}")
            if ntok(tok, path_line + body) > infile_cap:
                body = left_trunc(tok, body, infile_cap - ntok(tok, path_line))
                body = body[body.find("\n") + 1:]  # start at a line boundary
            inf = path_line + body
            room = max_tokens - ntok(tok, inf) - ntok(tok, line)
            if room < 64:
                continue
            cf = cf_full
            if len(enc_cf.input_ids) > room:
                c = enc_cf.offset_mapping[room - 1][1]
                cf = cf_full[:cf_full.rfind("\n", 0, c) + 1] + "\n"
            frags = [p for p in re.split(r"^# Path: .*$", cf, flags=re.M)[1:]]
            key = hashlib.md5(f"{r['repo_name']}|{r['file_path']}|{line}|{body_code[-300:]}".encode()).hexdigest()[:12]
            yield dict(source=f"repobench_{setting}", cut=cut, level=r["level"], orig_id=f"{setting}/{r['level']}/{i}",
                       dedup=key, repo=r["repo_name"], paths=paths,
                       block=cf, frags=frags, infile=inf, line_prefix="", line=line)


# ----------------------------------------------------------------------------------------------------------------------
# import masking

def mask_imports(infile, name):
    """Remove `name` from the import statements of the in-file part. Returns (new_infile, changed)."""
    changed = False

    def items_of(s):
        return [x.strip() for x in s.replace("\n", " ").split(",") if x.strip()]

    def keep(item):
        parts = item.split()
        base = parts[0]
        alias = parts[2] if len(parts) == 3 and parts[1] == "as" else None
        return not (base == name or alias == name or (alias is None and name in base.split(".")))

    def sub_from(m):
        nonlocal changed
        ind, mod, paren, plain = m.group(1), m.group(2), m.group(3), m.group(4)
        its = items_of(paren if paren is not None else plain)
        kept = [x for x in its if keep(x)]
        if len(kept) == len(its):
            return m.group(0)
        changed = True
        if not kept:
            return ""
        if paren is not None:
            return f"{ind}from {mod} import (\n" + "".join(f"{ind}    {x},\n" for x in kept) + f"{ind})"
        return f"{ind}from {mod} import {', '.join(kept)}"

    out = re.sub(r"^([ \t]*)from\s+(\S+)\s+import\s+(?:\(([^)]*)\)|([^\n(]+?))[ \t]*(?:#[^\n]*)?$", sub_from, infile, flags=re.M)

    def sub_imp(m):
        nonlocal changed
        ind, plain = m.group(1), m.group(2)
        its = items_of(plain)
        kept = [x for x in its if keep(x)]
        if len(kept) == len(its):
            return m.group(0)
        changed = True
        return "" if not kept else f"{ind}import {', '.join(kept)}"

    out = re.sub(r"^([ \t]*)import\s+([^\n]+?)[ \t]*(?:#[^\n]*)?$", sub_imp, out, flags=re.M)
    out = re.sub(r"\n[ \t]*\n(?=[ \t]*\n)", "\n", out) if changed else out
    return out, changed


# ----------------------------------------------------------------------------------------------------------------------
# what the name is in the cross-file block (tree-sitter)

def _walk(n):
    yield n
    for c in n.children:
        yield from _walk(c)


def block_roles(name, frags):
    R = set()
    for src in frags:
        R |= frag_roles(src).get(name, set())
    return R


@functools.lru_cache(maxsize=4096)
def frag_roles(src):
    """name -> set of roles, for every identifier of one cross-file fragment (cached: fragments repeat across cuts)"""
    out = collections.defaultdict(set)
    b = src.encode()
    tree = PARSER.parse(b)
    txt = lambda n: b[n.start_byte:n.end_byte].decode(errors="replace")  # noqa: E731
    for n in _walk(tree.root_node):
        if n.type != "identifier" or n.parent is None:
            continue
        R = out[txt(n)]
        if True:
            p = n.parent
            f = lambda fld: p.child_by_field_name(fld) == n  # noqa: E731
            if p.type == "function_definition" and f("name"):
                anc = p.parent
                while anc is not None and anc.type not in ("class_definition", "function_definition"):
                    anc = anc.parent
                R.add("def_method" if anc is not None and anc.type == "class_definition" else "def_function")
            elif p.type == "class_definition" and f("name"):
                R.add("def_class")
            elif p.type in ("parameters", "typed_parameter", "default_parameter", "typed_default_parameter"):
                R.add("def_parameter")
            elif p.type == "keyword_argument" and f("name"):
                R.add("use_keyword_argument")
            elif p.type == "attribute" and f("attribute"):
                gp = p.parent
                if gp is not None and gp.type == "assignment" and gp.child_by_field_name("left") == p and \
                        txt(p.child_by_field_name("object")) == "self":
                    R.add("def_self_attribute")
                elif gp is not None and gp.type == "call" and gp.child_by_field_name("function") == p:
                    R.add("use_member_call")
                else:
                    R.add("use_member")
            elif p.type == "assignment" and f("left"):
                anc = p.parent
                while anc is not None and anc.type not in ("class_definition", "function_definition", "module"):
                    anc = anc.parent
                R.add("def_class_attribute" if anc is not None and anc.type == "class_definition" else
                      "def_module_variable" if anc is None or anc.type == "module" else "def_local_variable")
            elif p.type in ("dotted_name", "aliased_import", "import_from_statement", "import_statement"):
                R.add("imported")
            elif p.type == "call" and f("function"):
                R.add("use_call")
            else:
                R.add("use_other")
    return dict(out)


DEF_PRIORITY = ["def_class", "def_function", "def_method", "def_module_variable", "def_class_attribute",
                "def_self_attribute", "def_parameter", "def_local_variable", "imported"]


def block_kind(R):
    for k in DEF_PRIORITY:
        if k in R:
            return k
    return "usage_only" if R else "none"


# ----------------------------------------------------------------------------------------------------------------------
# category of the completion site

def import_map(infile):
    """alias -> (full dotted path, is_module_import) for every import statement of the in-file part"""
    M = {}
    text = re.sub(r"\(([^)]*)\)", lambda m: m.group(1).replace("\n", " "), infile)  # join parenthesised imports
    for l in text.split("\n"):
        m = re.match(r"\s*import\s+([^#]+)", l)
        if m:
            for it in m.group(1).split(","):
                p = it.split()
                if p:
                    if len(p) == 3 and p[1] == "as":
                        M[p[2]] = p[0]
                    else:
                        M[p[0].split(".")[0]] = p[0].split(".")[0]
            continue
        m = re.match(r"\s*from\s+(\S+)\s+import\s+([^#]+)", l)
        if m:
            for it in m.group(2).split(","):
                p = it.split()
                if p and p[0] != "*":
                    M[p[2] if len(p) == 3 and p[1] == "as" else p[0]] = f"{m.group(1)}.{p[0]}"
    return M


def project_names(paths, repo):
    """path components of the repository's own files (to tell project modules from third-party libraries)"""
    P = set()
    for p in paths:
        parts = re.split(r"[/\\]", p)
        for x in parts:
            x = x[:-3] if x.endswith(".py") else x
            if x and x not in (".", ".."):
                P.add(x)
    for x in re.split(r"[/_\-.]", repo):
        if x:
            P.add(x)
    return P


def is_project_module(path, P):
    if path.startswith("."):
        return True
    return any(c in P for c in path.split(".")[:-1] or path.split("."))


def category(before, rest, name, kind, modules):
    """before = gold line text before the name, rest = text after it. Returns a category or 'drop:<why>'."""
    bs = before.rstrip()
    nxt = rest[:1]
    if "#" in before or before.count('"') % 2 or before.count("'") % 2:
        return "drop:string_or_comment"
    if re.match(r"\s*(async\s+)?(def|class)\s+$", before):
        return "drop:defined_on_this_line"
    if IMPORT_LINE.match(before) or re.match(r"\s*from\s", before):
        return "drop:import_line"
    if re.fullmatch(r"\s*(\(?\s*[\w\s,*]*)?", before) and re.match(r"\s*(:[^=]*)?(=(?!=)|,|\))", rest) and "(" not in before.strip("( "):
        return "drop:new_variable"
    if re.search(r"[(,]\s*$", bs) and re.match(r"\s*=(?!=)", rest):
        return "keyword_argument"
    if kind == "def_class":
        return "class_name"
    if re.fullmatch(r"_?[A-Z][A-Z0-9_]*", name) and len(name.strip("_")) > 1:
        return "constant"
    if re.fullmatch(r"_?[A-Z][a-z0-9]+[A-Za-z0-9]*", name):
        return "class_name"
    dot = before.endswith(".")
    obj = re.search(r"([A-Za-z_]\w*)\.$", before)
    if dot:
        if nxt == "(":
            if kind == "def_function" or (kind != "def_method" and obj and obj.group(1) in modules):
                return "function_call"
            return "method_call"
        return "attribute"
    if nxt == "(":
        return "function_call"
    return "drop:other"


TYPING_NAMES = set(getattr(typing, "__all__", [])) | {"Type", "Any", "Optional", "Union", "List", "Dict", "Tuple", "Set",
                                                      "Callable", "Iterable", "Iterator", "Sequence", "Mapping"}


def library_callee(r):
    """keyword_argument items: is the called function imported from a third-party library?"""
    block, infile = r["prompt"][:r["block_chars"]], r["prompt"][r["block_chars"]:]
    text = r["prompt"][-3000:] + r["trailing_ws"]
    depth = 0
    for k in range(len(text) - 1, -1, -1):  # innermost unclosed "(" before the cursor
        ch = text[k]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                m = re.search(r"([A-Za-z_]\w*)(?:\s*\.\s*[A-Za-z_]\w*)*\s*$", text[:k])
                if not m:
                    return False
                imap = import_map(infile)
                paths = re.findall(r"^# Path: (.*)$", block, re.M) + re.findall(r"found in (\S+)", block)
                P = project_names(paths, r["repo"])
                root = m.group(1)
                return root in imap and not is_project_module(imap[root], P)
            depth -= 1
    return False


# ----------------------------------------------------------------------------------------------------------------------

def candidates(src, tok, max_len):
    block, infile, line_prefix, line = src["block"], src["infile"], src["line_prefix"], src["line"]
    imap = import_map(infile)
    P = project_names(src["paths"], src["repo"])
    modules = {a for a, path in imap.items() if a[:1].islower()}
    seen = set()
    for m in IDENT.finditer(line):
        name, s = m.group(0), m.start()
        if s < len(line_prefix) or name in SKIP or name in seen:
            continue
        seen.add(name)
        w = word_re(name)
        if w.search(line[:s]):
            continue
        R = block_roles(name, src["frags"])
        if not R or not w.search(block):  # (tree-sitter can report pieces like `x512` of `512x512` in broken text)
            continue  # not an identifier in the cross-file code (path headers, strings, comments only)
        # third-party names are not cross-file names of this repository: drop them
        if name in imap and not is_project_module(imap[name], P):
            continue
        root = re.search(r"([A-Za-z_]\w*)(\s*\.\s*[A-Za-z_]\w*)*\s*\.$", line[:s])
        if root and root.group(1) in imap and not is_project_module(imap[root.group(1)], P):
            continue
        new_infile, masked = mask_imports(infile, name) if w.search(infile) else (infile, False)
        if w.search(new_infile):
            continue  # the name is in the current file's code: not cross-file only
        kind = block_kind(R)
        cat = category(line[:s], line[s + len(name):], name, kind, modules)
        prompt = block + new_infile + line[:s]
        prompt_trim = prompt.rstrip(" \t")
        ws = prompt[len(prompt_trim):]
        enc = tok(prompt_trim + ws + name, return_offsets_mapping=True)
        n_prompt = len(tok(prompt_trim).input_ids)
        if len(enc.input_ids) + 50 > max_len:
            continue
        span = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > len(prompt_trim)]
        if not span or enc.offset_mapping[span[-1]][1] != len(prompt_trim) + len(ws) + len(name):
            continue
        if enc.input_ids[:span[0]] != tok(prompt_trim).input_ids[:span[0]]:
            continue  # the prompt's own tokens change when the name is appended: not a clean boundary
        last = max(mm.end() for mm in w.finditer(block))
        dist = sum(1 for a, b in enc.offset_mapping if a >= last and b <= len(prompt_trim))
        yield dict(source=src["source"], cut=src["cut"], level=src["level"], at_original_cursor=s == len(line_prefix), orig_id=src["orig_id"], repo=src["repo"],
                   dedup=src.get("dedup", src["orig_id"]), category=cat, name=name, block_kind=kind,
                   import_masked=masked, name_ntok=len(span),  # tokens after the trimmed prompt (whitespace + name)
                   distance_tokens=dist, prompt_tokens=n_prompt, block_chars=len(block),
                   prompt=prompt_trim, trailing_ws=ws, target=name, line_rest=line[s + len(name):], gold_line=line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cceval_dir", required=True)
    ap.add_argument("--repobench_dir", required=True)
    ap.add_argument("--tokenizer", default="m-a-p/transformer_1.3B_baseline")
    ap.add_argument("--out", default="benchmark/data")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--levels", default="2k,4k,8k,12k,16k,24k,32k")
    ap.add_argument("--infile_cap", type=int, default=1024)
    ap.add_argument("--per_category", type=int, default=642, help="split evenly over the distance bins")
    ap.add_argument("--distance_bins", default="800,1300", help="bin edges in tokens (name mention -> cursor)")
    ap.add_argument("--repo_cap", type=int, default=8, help="max items per repository per category")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generic_repos", type=int, default=3,
                    help="drop names that are candidates in at least this many repositories (generic / library names)")
    ap.add_argument("--max_earlier", type=int, default=12, help="earlier-line cuts per RepoBench item")
    ap.add_argument("--original_ids", default="results_tpu/sol_halves.json", help="the 363 CCEval items of the old set")
    ap.add_argument("--reuse_candidates", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cand_path = os.path.join(args.out, "candidates.jsonl")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    if not args.reuse_candidates:
        levels = args.levels.split(",")
        n_src = collections.Counter()
        with open(cand_path, "w") as f:
            srcs = [cceval_sources(tok, args.cceval_dir, args.max_len)]
            for setting in ("cross_file_first", "cross_file_random"):
                srcs.append(repobench_sources(tok, args.repobench_dir, setting, levels, args.max_len, args.infile_cap,
                                              max_earlier=args.max_earlier))
            for gen in srcs:
                for src in gen:
                    n_src[src["source"]] += 1
                    for c in candidates(src, tok, args.max_len):
                        f.write(json.dumps(c) + "\n")
        print("source lines:", dict(n_src))

    rows = [json.loads(l) for l in open(cand_path)]
    # identical RepoBench lines can occur in both settings: keep one
    seen, uniq = set(), []
    for r in rows:
        k = (r["dedup"], r["name"])
        if k in seen:
            continue
        seen.add(k); uniq.append(r)
    rows = uniq
    pool_raw = collections.Counter(r["category"] for r in rows)
    print("candidate pool before noise filters:", dict(sorted(pool_raw.items())))

    # noise filters (see README): generic names, parameter definitions, self.x definitions, self.x seen only as usage
    name_repos = collections.defaultdict(set)
    for r in rows:
        if not r["category"].startswith("drop:"):
            name_repos[r["name"]].add(r["repo"])
    dropped = collections.Counter()
    kept = []
    for r in rows:
        if r["category"].startswith("drop:"):
            continue
        before = r["gold_line"][:len(r["gold_line"]) - len(r["line_rest"]) - len(r["name"])]
        why = None
        if len(name_repos[r["name"]]) >= args.generic_repos:
            why = "generic_name"
        elif r["category"] == "keyword_argument" and re.match(r"\s*(async\s+)?def\s", r["gold_line"]):
            why = "parameter_definition"
        elif re.search(r"\bself\.$", before) and re.match(r"\s*(:[^=]*)?=(?!=)", r["line_rest"]):
            why = "self_attribute_definition"
        elif re.search(r"\bself\.$", before) and r["block_kind"] == "usage_only":
            why = "self_member_usage_only"
        elif r["name"] in TYPING_NAMES:
            why = "typing_name"
        else:
            infile = r["prompt"][r["block_chars"]:]
            if infile.count('"""') % 2 or infile.count("'''") % 2:
                why = "inside_docstring"
            elif r["category"] == "keyword_argument" and library_callee(r):
                why = "library_call_keyword"
        if why:
            dropped[(r["category"], why)] += 1
        else:
            kept.append(r)
    rows = kept
    pool = collections.Counter(r["category"] for r in rows)
    print("candidate pool after noise filters:", dict(sorted(pool.items())))

    # distance bins: tokens from the end of the last mention of the name in the cross-file block to the cursor
    edges = [int(x) for x in args.distance_bins.split(",")]
    names = [f"<{edges[0]}"] + [f"{a}-{b - 1}" for a, b in zip(edges, edges[1:])] + [f">={edges[-1]}"]

    def dbin(d):
        for e, nm in zip(edges, names):
            if d < e:
                return nm
        return names[-1]

    for r in rows:
        r["distance_bin"] = dbin(r["distance_tokens"])
    cell_pool = collections.Counter((r["category"], r["distance_bin"]) for r in rows)
    print("pool per category x distance bin:")
    for cat in CATEGORIES:
        print(f"  {cat:18s}", {b: cell_pool[(cat, b)] for b in names})

    rng = random.Random(args.seed)
    bench = []
    quota = args.per_category // len(names)
    for cat in CATEGORIES:
        per_line, per_repo = set(), collections.Counter()
        for b in names:
            c = [r for r in rows if r["category"] == cat and r["distance_bin"] == b]
            rng.shuffle(c)
            picked = []
            # round-robin over (source, cut) so that each cell draws from every source that has it
            by_src = collections.defaultdict(list)
            for r in c:
                by_src[(r["source"], r["cut"])].append(r)
            queues = [by_src[s] for s in sorted(by_src)]
            while len(picked) < quota and any(queues):
                for q in queues:
                    while q:
                        r = q.pop()
                        if r["dedup"] in per_line or per_repo[r["repo"]] >= args.repo_cap:
                            continue
                        per_line.add(r["dedup"]); per_repo[r["repo"]] += 1; picked.append(r)
                        break
                    if len(picked) >= quota:
                        break
            if len(picked) < quota:
                print(f"  short: {cat} {b}: {len(picked)} of {quota}")
            bench += picked
    old = set(json.load(open(args.original_ids))) if os.path.exists(args.original_ids) else set()
    for i, r in enumerate(bench):
        r["id"] = f"xfn-{r['category']}-{i:05d}"
        r["in_old_cceval_set"] = r["source"] == "cceval" and r["orig_id"] in old and r["at_original_cursor"]
    with open(os.path.join(args.out, "xfile_names_v1.jsonl"), "w") as f:
        for r in bench:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out, "item_ids.tsv"), "w") as f:  # small, tracked in git: the exact item list
        f.write("id\tcategory\tdistance_bin\tsource\tcut\tlevel\torig_id\tname\trepo\n")
        for r in bench:
            f.write("\t".join(str(r[k]) for k in ("id", "category", "distance_bin", "source", "cut", "level", "orig_id",
                                                  "name", "repo")) + "\n")

    stats = {"pool_before_filters": {k: v for k, v in pool_raw.items()},
             "dropped_by_filters": {f"{c}/{w}": n for (c, w), n in sorted(dropped.items())},
             "pool": dict(pool), "distance_bins": names,
             "pool_per_cell": {f"{c}/{b}": n for (c, b), n in sorted(cell_pool.items())}, "benchmark": {}}
    for cat in CATEGORIES:
        b = [r for r in bench if r["category"] == cat]
        if not b:
            continue
        stats["benchmark"][cat] = dict(
            n=len(b), sources=dict(collections.Counter(f"{r['source']}/{r['cut']}" for r in b)),
            repos=len({r["repo"] for r in b}), import_masked=sum(r["import_masked"] for r in b),
            block_kind=dict(collections.Counter(r["block_kind"] for r in b).most_common()),
            distance_bins=dict(collections.Counter(r["distance_bin"] for r in b)),
            name_ntok_mean=round(sum(r["name_ntok"] for r in b) / len(b), 2),
            distance_tokens_median=sorted(r["distance_tokens"] for r in b)[len(b) // 2],
            prompt_tokens_median=sorted(r["prompt_tokens"] for r in b)[len(b) // 2])
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats["benchmark"], indent=1))


if __name__ == "__main__":
    main()
