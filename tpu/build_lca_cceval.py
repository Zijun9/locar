"""Long Code Arena project-level code completion (JetBrains-Research/lca-project-level-code-completion on Hugging Face,
Python, Apache-2.0; arXiv 2406.11612) converted to the CrossCodeEval line-completion format, so that tf_eval.py and
fix_eval.py read it as one more CrossCodeEval "language":  --lang lca  ->  $CCEVAL_DIR/lca/line_completion.jsonl and
line_completion_rg1_bm25.jsonl. CPU only, no model.

One item per completion line of the dataset that has a target name. The target name is the first NAME token of the
line (Python tokenizer, so not inside strings or comments) that
  - is defined with def / class in another .py file of the repository snapshot, and
  - is not defined with def / class in the completion file, is not a keyword, a builtin or an attribute of a builtin
    type (get, add, items, ...), and is not on an import statement.
As in CrossCodeEval the prompt ends right before the target name and the ground truth is the rest of the statement
(to the last code token of the logical line). The target is chosen without looking at the retrieved block, so the
buckets (name only in the block / in the file / in neither) fall out of the prompt as they do for CrossCodeEval.

Cross-file block: the CrossCodeEval RG-1 BM25 recipe (amazon-science/cceval prompt_builder/augment_with_cfc.py with the
run.sh settings): other .py files ordered by path distance, empty lines dropped, 10-line non-overlapping chunks, the
first 1000 chunks ranked, query = the last 10 non-empty prompt lines, BM25Okapi, for each hit the chunk that follows
it in its file, top 5. Two differences: BM25 tokens are re.findall(r"\w+") (the recipe runs nltk word_tokenize first),
and BM25Okapi is reimplemented below so that the txla venv needs no extra package (test_build_lca.py compares it with
rank_bm25 when that is installed).

The keyword / builtin lists and the tokenizer are those of the running Python (3.10 on the VM; from 3.12 the tokenizer
also reports names inside f-strings, which would add a few targets).

  python tpu/build_lca_cceval.py --download        # parquet files -> $LCA_DIR (default ~/data/lca), about 3.2 GB
  python tpu/build_lca_cceval.py                   # -> $CCEVAL_DIR/lca/*.jsonl and lca_stats.json
"""
import argparse
import builtins
import collections
import io
import json
import keyword
import math
import os
import re
import time
import tokenize

HF = "https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion/resolve/main/data"
SHARDS = {"small_context": 1, "medium_context": 2, "large_context": 6, "huge_context": 11}
CATS = ["inproject", "infile", "commited", "common", "non_informative", "random"]   # "commited": the dataset's spelling
CHUNK_SIZE = SLIDING_WINDOW_SIZE = QUERY_LENGTH = 10    # augment_with_cfc.py
MAX_CHUNKS, MAX_FILES, TOP_K = 1000, 1000, 5            # run.sh (RG-1)
DEF = re.compile(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+([A-Za-z_][A-Za-z0-9_]*)", re.M)
WORD = re.compile(r"\w+")
_TYPES = (str, bytes, bytearray, list, dict, set, frozenset, tuple, int, float, complex, bool, object, type, range,
          slice, memoryview, BaseException)
BUILTIN = set(dir(builtins)) | {a for t in _TYPES for a in dir(t)}
_SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING,
         tokenize.ENDMARKER}


class BM25:
    """rank_bm25.BM25Okapi with its defaults (k1 1.5, b 0.75, epsilon 0.25): the same scores, from postings."""

    def __init__(self, docs):
        import numpy as np
        self.np = np
        self.n = len(docs)
        dl = [len(d) for d in docs]
        avgdl = sum(dl) / self.n
        post = collections.defaultdict(list)
        for j, d in enumerate(docs):
            for w, f in collections.Counter(d).items():
                post[w].append((j, f))
        idf, neg, s = {}, [], 0.0
        for w, p in post.items():
            v = math.log(self.n - len(p) + 0.5) - math.log(len(p) + 0.5)
            idf[w] = v
            s += v
            if v < 0:
                neg.append(w)
        eps = 0.25 * (s / len(idf))
        for w in neg:
            idf[w] = eps
        self.idf = idf
        dl = np.array(dl)
        self.post = {}
        for w, p in post.items():
            j = np.array([a for a, _ in p])
            f = np.array([b for _, b in p])
            self.post[w] = (j, f * (1.5 + 1) / (f + 1.5 * (1 - 0.75 + 0.75 * dl[j] / avgdl)))

    def scores(self, query):
        sc = self.np.zeros(self.n)
        for q in query:
            p = self.post.get(q)
            if p is not None:
                sc[p[0]] += (self.idf.get(q) or 0) * p[1]
        return sc.tolist()


def file_distance(src_file, dest_file):   # cceval prompt_builder/utils.py
    try:
        cp = os.path.commonpath([src_file, dest_file])
        return os.path.relpath(src_file, cp).count(os.sep) + os.path.relpath(dest_file, cp).count(os.sep)
    except Exception:
        return -1


class RepoIndex:
    """Chunks of the other .py files of one repository snapshot and the BM25 index over the first MAX_CHUNKS."""

    def __init__(self, snapshot, current_file):
        files = {f: c for f, c in zip(snapshot["filename"], snapshot["content"])
                 if f.endswith(".py") and f != current_file and c}
        order = sorted((file_distance(f, current_file), f) for f in files)
        order = [f for d, f in order if d != -1][:MAX_FILES]
        self.chunks, self.ids = [], []
        for f in order:
            lines = [l for l in files[f].split("\n") if l.strip()]
            c_id = 0
            for i in range(0, len(lines), SLIDING_WINDOW_SIZE):
                c = "\n".join(lines[i:i + CHUNK_SIZE])
                if WORD.search(c):
                    self.chunks.append(c)
                    self.ids.append(f"{f}|{c_id}")
                    c_id += 1
        self.id2idx = {c: j for j, c in enumerate(self.ids)}
        self.cand = self.ids[:MAX_CHUNKS]
        self.bm25 = BM25([WORD.findall(c) for c in self.chunks[:MAX_CHUNKS]]) if self.chunks else None
        self.defs = set()
        for c in files.values():
            self.defs.update(DEF.findall(c))

    def retrieve(self, prompt):
        """-> [{retrieved_chunk, filename, score}] (RG-1: the chunk after each of the best-matching chunks)."""
        if self.bm25 is None:
            return []
        q = "\n".join([pl for pl in prompt.split("\n") if pl.strip()][-QUERY_LENGTH:])
        ranked = sorted(zip(self.bm25.scores(WORD.findall(q)), self.cand), reverse=True)
        out, seen = [], []
        for score, _id in ranked:
            fname, c_id = _id.rsplit("|", 1)
            nxt = f"{fname}|{int(c_id) + 1}"
            add = self.chunks[self.id2idx[nxt]] if nxt in self.id2idx else self.chunks[self.id2idx[_id]]
            if add not in seen:
                seen.append(add)
                out.append({"retrieved_chunk": add, "filename": fname, "score": score})
                if len(out) == TOP_K:
                    break
        return out


def cfc_text(cfc):   # the "text" field as augment_with_cfc.py writes it (the eval rebuilds the block from "list")
    t = "# Here are some relevant code fragments from other files of the repo:\n\n"
    for c in cfc:
        t += f"# the below code fragment can be found in:\n# {c['filename']}\n"
        t += "\n".join(f"# {cl}" for cl in c["retrieved_chunk"].strip("\n").splitlines()) + "\n\n"
    return t


def scan(content):
    """Tokenize a file. -> (names, ok_rows): names[row] = [(col, name, first token of the statement, (end row, end col)
    of the statement's last code token)] for the NAME tokens of 1-based physical row `row`; ok_rows = rows covered by
    complete statements (tokenizing stops at the first error)."""
    names, ok_rows, cur = collections.defaultdict(list), set(), []

    def flush():
        if cur:
            first, end = cur[0].string, cur[-1].end
            for t in cur:
                if t.type == tokenize.NAME:
                    names[t.start[0]].append((t.start[1], t.string, first, end))
            ok_rows.update(range(cur[0].start[0], end[0] + 1))
            cur.clear()

    try:
        for t in tokenize.generate_tokens(io.StringIO(content).readline):
            if t.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
                flush()
            elif t.type not in _SKIP:
                cur.append(t)
    except (tokenize.TokenError, SyntaxError, ValueError):
        pass
    return names, ok_rows


def find_target(names, row, defs_other, defs_here):
    """-> (col, name, statement end) of the target on this row, or a reason string."""
    toks = names.get(row)
    if not toks:
        return "no_name_token"
    if toks[0][2] in ("import", "from"):
        return "import_statement"
    for col, name, _, end in toks:
        if name in defs_other and name not in defs_here and not keyword.iskeyword(name) and name not in BUILTIN:
            return col, name, end
    return "no_project_name"


def convert(split, lca_dir, limit=None):
    import pyarrow.parquet as pq
    stats = {c: collections.Counter() for c in CATS}
    dp = 0
    for i in range(SHARDS[split]):
        f = os.path.join(lca_dir, split, f"test-{i:05d}-of-{SHARDS[split]:05d}.parquet")
        for batch in pq.ParquetFile(f).iter_batches(batch_size=2):
            for r in batch.to_pylist():
                if limit and dp >= limit:
                    return
                content, fname = r["completion_file"]["content"], r["completion_file"]["filename"]
                lines = content.split("\n")
                starts = [0]
                for l in lines:
                    starts.append(starts[-1] + len(l) + 1)
                names, ok_rows = scan(content)
                defs_here = set(DEF.findall(content))
                index = RepoIndex(r["repo_snapshot"], fname)
                for cat in CATS:
                    for L in sorted(r["completion_lines"].get(cat) or []):
                        st = stats[cat]
                        st["lines"] += 1
                        if not 0 <= L < len(lines) or L + 1 not in ok_rows:
                            st["not_tokenized"] += 1
                            continue
                        tgt = find_target(names, L + 1, index.defs, defs_here)
                        if isinstance(tgt, str):
                            st[tgt] += 1
                            continue
                        col, name, (erow, ecol) = tgt
                        a, b = starts[L] + col, starts[erow - 1] + ecol
                        if content[a:a + len(name)] != name or b <= a:
                            st["offset_mismatch"] += 1
                            continue
                        st["items"] += 1
                        prompt = content[:a]
                        ex = {"prompt": prompt, "groundtruth": content[a:b], "right_context": content[b:],
                              "metadata": {"task_id": f"lca_{split.split('_')[0]}_{dp:04d}_{L}", "repository": r["repo"],
                                           "file": fname, "commit": r["commit_hash"], "split": split, "category": cat,
                                           "line": L, "name": name, "groundtruth_start_lineno": L}}
                        cfc = index.retrieve(prompt)
                        if cfc:
                            st["items_with_block"] += 1
                        yield ex, cfc, stats
                dp += 1
    yield None, None, stats


def download(lca_dir, splits):
    import urllib.request
    for s in splits:
        os.makedirs(os.path.join(lca_dir, s), exist_ok=True)
        for i in range(SHARDS[s]):
            name = f"test-{i:05d}-of-{SHARDS[s]:05d}.parquet"
            dst = os.path.join(lca_dir, s, name)
            if not os.path.exists(dst):
                print("download", s, name, flush=True)
                urllib.request.urlretrieve(f"{HF}/{s}/{name}", dst + ".part")
                os.replace(dst + ".part", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="small_context,medium_context,large_context,huge_context")
    ap.add_argument("--download", action="store_true", help="only fetch the parquet files")
    ap.add_argument("--limit", type=int, default=None, help="datapoints per split (smoke test)")
    ap.add_argument("--out", default=None, help="default $CCEVAL_DIR/lca")
    a = ap.parse_args()
    lca_dir = os.environ.get("LCA_DIR", os.path.expanduser("~/data/lca"))
    splits = a.splits.split(",")
    if a.download:
        download(lca_dir, splits)
        return
    out = a.out or os.path.join(os.environ.get("CCEVAL_DIR", os.path.expanduser("~/data/cceval/extracted")), "lca")
    os.makedirs(out, exist_ok=True)
    t0, all_stats = time.time(), {}
    with open(os.path.join(out, "line_completion.jsonl"), "w") as f0, \
            open(os.path.join(out, "line_completion_rg1_bm25.jsonl"), "w") as f1:
        for s in splits:
            n = 0
            for ex, cfc, stats in convert(s, lca_dir, a.limit):
                all_stats[s] = {c: dict(v) for c, v in stats.items()}
                if ex is None:
                    continue
                f0.write(json.dumps(ex) + "\n")
                ex["crossfile_context"] = {"text": cfc_text(cfc), "list": cfc} if cfc else {}
                f1.write(json.dumps(ex) + "\n")
                n += 1
            print(f"{s}: {n} items, {time.time() - t0:.0f}s", flush=True)
    json.dump(all_stats, open(os.path.join(out, "lca_stats.json"), "w"), indent=1)
    tot = collections.Counter()
    for s in all_stats.values():
        for c in s.values():
            tot.update(c)
    print("total:", dict(tot))
    print("wrote", out)


if __name__ == "__main__":
    main()
