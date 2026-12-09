"""Training data for the attention-branch pilot: Python files with same-repo cross-file snippets prepended in the
CrossCodeEval layout, length 2048, loss mask on the in-file tokens only.

Source: codeparrot/codeparrot-clean shards (public GitHub Python files with repo_name and path), grouped by repository.
Excluded: every repository that appears in the CrossCodeEval Python / RepoBench Python test sets (matched by
owner/repo, case-insensitive; CrossCodeEval names are "owner-repo-commit"); the overlap count is written to the manifest.
Per target file: snippets are taken from other files of the same repository, 10-line windows ranked by identifier
overlap with the first 2/3 of the target file (a BM25-like stand-in for the retrieval used by CrossCodeEval), block at
most 512 tokens, written as "# the below code fragment is found in {path}" + commented lines, as bench_eval does.
The in-file part fills the rest of the 2048 tokens (a window of the target file, ending at a random line).
  python tpu/build_train_data.py --tok m-a-p/1.3B-100B-GatedDeltaNet-pure --name map --tokens 60000000
      ->  ~/data/train_py/{name}.ids.npy [N, 2048] int32, {name}.mask.npy uint8, {name}.manifest.json
"""
import argparse
import glob
import gzip
import json
import os
import random
import re

import numpy as np

ID = re.compile(r"[A-Za-z_]\w*")


def excluded_repos():
    ex = set()
    cc = os.path.expanduser("~/data/cceval/extracted/python/line_completion_rg1_bm25.jsonl")
    for l in open(cc):
        ex.add(("cc", json.loads(l)["metadata"]["repository"].lower()))
    import pandas as pd
    for f in glob.glob(os.path.expanduser("~/data/repobench/python/data/*.parquet")):
        for r in pd.read_parquet(f, columns=["repo_name"])["repo_name"]:
            ex.add(("rb", r.lower()))
    return ex


def is_excluded(repo, ex_rb, ex_cc_prefix):
    r = repo.lower()
    if r in ex_rb:
        return True
    dash = r.replace("/", "-")
    return any(c.startswith(dash + "-") for c in ex_cc_prefix.get(dash[:6], ()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokens", type=int, default=60_000_000)
    ap.add_argument("--L", type=int, default=2048)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    rng = random.Random(a.seed)
    ex = excluded_repos()
    ex_rb = {r for k, r in ex if k == "rb"}
    ex_cc = {}
    for k, r in ex:
        if k == "cc":
            ex_cc.setdefault(r[:6], []).append(r)
    repos, n_ex, seen_ex = {}, 0, set()
    for f in sorted(glob.glob(os.path.expanduser("~/data/train_py/file-*.json.gz"))):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            if is_excluded(r["repo_name"], ex_rb, ex_cc):
                n_ex += 1; seen_ex.add(r["repo_name"]); continue
            if len(r["content"]) < 400:
                continue
            repos.setdefault(r["repo_name"], []).append((r["path"], r["content"]))
    repos = {k: v for k, v in repos.items() if len(v) >= 2}
    names = sorted(repos); rng.shuffle(names)
    ids_out, mask_out, total = [], [], 0
    hdr = "# Here are some relevant code fragments from other files of the repo:\n\n"
    for rn in names:
        files = repos[rn]
        for ti in rng.sample(range(len(files)), min(len(files), 4)):
            path, content = files[ti]
            lines = content.split("\n")
            if len(lines) < 30:
                continue
            end = rng.randint(len(lines) // 3, len(lines))
            target = "\n".join(lines[:end])
            query = set(ID.findall("\n".join(lines[: max(1, 2 * end // 3)])))
            wins = []
            for j, (p2, c2) in enumerate(files):
                if j == ti:
                    continue
                l2 = c2.split("\n")
                for s in range(0, max(1, len(l2) - 9), 5):
                    w = "\n".join(l2[s:s + 10])
                    ov = len(query & set(ID.findall(w)))
                    if ov:
                        wins.append((ov, rng.random(), p2, w))
            wins.sort(reverse=True)
            block, used = hdr, len(tok(hdr).input_ids)
            for ov, _, p2, w in wins[:8]:
                add = f"# the below code fragment is found in {p2}\n" + "\n".join(f"# {x}" for x in w.split("\n") if x) + "\n\n"
                n = len(tok(add, add_special_tokens=False).input_ids)
                if used + n > a.block:
                    break
                block += add; used += n
            b_ids = tok(block).input_ids if len(block) > len(hdr) else []
            t_ids = tok(target, add_special_tokens=False).input_ids
            room = a.L - len(b_ids)
            t_ids = t_ids[-room:]
            seq = b_ids + t_ids
            if len(t_ids) < 256:
                continue
            m = [0] * len(b_ids) + [1] * len(t_ids)
            pad = a.L - len(seq)
            seq = seq + [tok.eos_token_id] * pad; m = m + [0] * pad
            ids_out.append(seq); mask_out.append(m); total += a.L
            if total >= a.tokens:
                break
        if total >= a.tokens:
            break
    out = os.path.expanduser(f"~/data/train_py/{a.name}")
    np.save(out + ".ids.npy", np.array(ids_out, dtype=np.int32))
    np.save(out + ".mask.npy", np.array(mask_out, dtype=np.uint8))
    man = {"sequences": len(ids_out), "tokens": total, "repos_used": len(names), "files_excluded": n_ex,
           "excluded_repos_seen": sorted(seen_ex), "exclusion_list_size": len(ex), "source": "codeparrot/codeparrot-clean shards 1-2",
           "with_block": int(sum(1 for m in mask_out if m[0] == 0))}
    json.dump(man, open(out + ".manifest.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "excluded_repos_seen"}), len(seen_ex))


if __name__ == "__main__":
    main()
