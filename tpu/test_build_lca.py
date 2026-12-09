"""build_lca_cceval.py on a synthetic repository (CPU, no data, no model).
1. BM25 gives the scores of rank_bm25.BM25Okapi (skipped when rank_bm25 is not installed).
2. Target choice: the first project-defined NAME token of the line; names in strings / comments, on import
   statements, defined in the completion file, builtins and attributes of builtin types are not targets.
3. prompt + groundtruth + right_context is the file; the ground truth starts with the name and ends at the last code
   token of the statement.
4. Retrieval returns the chunk after the best-matching chunk and never a chunk of the completion file.
  python tpu/test_build_lca.py
"""
import random
import sys

import build_lca_cceval as B

OTHER = "\n".join(
    ["import os", "", "def load_profile(path, strict=False):", "    data = open(path).read()"]
    + [f"    step_{i} = data[{i}]" for i in range(8)]
    + ["    return data", "", "class MergedProfile:", "    def get(self, key):", "        return key",
       "    def merge_all(self, others):", "        return others"]
    + [f"FILLER_{i} = {i}" for i in range(30)])
CUR = '''import os
from pkg.loader import load_profile

def local_helper(x):
    return x

def run(path):
    text = "load_profile is only text here"  # load_profile in a comment
    a = local_helper(path)
    b = os.path.join(path, "x")
    prof = load_profile(
        path,
        strict=True,
    )  # trailing comment
    merged = MergedProfile().merge_all([prof])
    return merged.get("k")
'''


def main():
    bad = 0

    def check(ok, msg):
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {msg}", flush=True)

    # 1. BM25
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(60)]
    docs = [[rng.choice(vocab) for _ in range(rng.randint(3, 40))] for _ in range(200)]
    try:
        from rank_bm25 import BM25Okapi
        ref, mine = BM25Okapi(docs), B.BM25(docs)
        worst = 0.0
        for _ in range(50):
            q = [rng.choice(vocab + ["unseen"]) for _ in range(rng.randint(1, 30))]
            a, b = ref.get_scores(q).tolist(), mine.scores(q)
            worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
        check(worst < 1e-12, f"BM25 vs rank_bm25.BM25Okapi: max abs score difference {worst:.2e}")
    except ImportError:
        print("     rank_bm25 not installed: BM25 comparison skipped", flush=True)

    # 2. / 3. targets
    snap = {"filename": ["pkg/loader.py", "pkg/app.py", "README.md"], "content": [OTHER, CUR, "load_profile docs"]}
    idx = B.RepoIndex(snap, "pkg/app.py")
    check({"load_profile", "MergedProfile", "merge_all", "get"} <= idx.defs and "local_helper" not in idx.defs,
          f"definitions of the other files: {sorted(idx.defs)}")
    names, ok_rows = B.scan(CUR)
    here = set(B.DEF.findall(CUR))
    lines = CUR.split("\n")
    want = {1: "import_statement", 7: "no_project_name", 8: "no_project_name", 9: "no_project_name",
            10: "load_profile", 14: "MergedProfile", 15: "no_project_name"}
    for L, exp in want.items():
        t = B.find_target(names, L + 1, idx.defs, here)
        got = t if isinstance(t, str) else t[1]
        check(got == exp, f"line {L} ({lines[L].strip()[:40]!r}): {got} (expected {exp})")
    starts = [0]
    for l in lines:
        starts.append(starts[-1] + len(l) + 1)
    col, name, (er, ec) = B.find_target(names, 11, idx.defs, here)
    a, b = starts[10] + col, starts[er - 1] + ec
    gt = CUR[a:b]
    check(gt.startswith("load_profile(") and gt.endswith(")") and "trailing comment" not in gt and gt.count("\n") == 3,
          f"ground truth is the rest of the statement: {gt!r}")
    check(CUR[:a].endswith("prof = ") and CUR[:a] + gt + CUR[b:] == CUR, "prompt + groundtruth + right_context == file")

    # 4. retrieval
    cfc = idx.retrieve(CUR[:a])
    check(bool(cfc) and all(c["filename"] == "pkg/loader.py" for c in cfc),
          f"retrieved {len(cfc)} chunks, all from the other .py file")
    best = max(range(len(idx.cand)), key=lambda j: idx.bm25.scores(B.WORD.findall(CUR[:a]))[j])
    check(cfc[0]["retrieved_chunk"] == idx.chunks[min(best + 1, len(idx.chunks) - 1)],
          "first retrieved chunk is the chunk after the best match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
