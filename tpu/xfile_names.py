"""Adapter for Feiyang's xfile-names v1 benchmark (origin/benchmark, `benchmark/README.md`; not merged into main).
Yields items in the shape fix_eval uses for RepoBench (rbxfile.items): the prompt is the item's `prompt` (its trailing
spaces / tabs already removed into `trailing_ws`); teacher forcing tokenizes `prompt + trailing_ws + target` and the
name tokens are those that end after the prompt (a space merged into the first name token belongs to the name), as the
README prescribes; generation starts from `prompt` and is scored by the first identifier. The cross-file block is the
first `block_chars` characters. noctx=True keeps only the current-file part (a one-character stub stands in for the
block so fix_eval's block handling stays inert; with tau 2 nothing reads it).
  XNAMES=~/xfile_bench/out/xfile_names_v1.jsonl python tpu/fix_eval.py ... --bench xnames
"""
import json
import os


def items(tok, path=None, noctx=False):
    path = path or os.environ.get("XNAMES", os.path.expanduser("~/xfile_bench/out/xfile_names_v1.jsonl"))
    for l in open(path):
        r = json.loads(l)
        prompt, tw = r["prompt"], r.get("trailing_ws", "")
        target = r.get("target", r["name"])
        cl = r["block_chars"]
        if noctx:
            prompt, cl = prompt[cl:], 1
        full = prompt + tw + target
        enc = tok(full, return_offsets_mapping=True)
        span = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > len(prompt)]
        if not span or enc.offset_mapping[span[-1]][1] != len(full):
            continue
        yield {"id": r["id"], "text": prompt, "ctx_len": cl, "gt": tw + target, "name": r["name"],
               "ids": enc.input_ids, "first": span[0], "category": r.get("category"),
               "distance_tokens": r.get("distance_tokens")}
