"""Per-token masks for the v2 branch, from build_train_data.py output:
  {name}.bkm.npy  block identifier tokens: in the cross-file block (before the first in-file token), every piece of a
                  non-keyword identifier (gold-free; fix_eval --branch_restrict uses the same rule, block_mask)
  {name}.cw.npy   copy targets (training labels only): in-file tokens that start an identifier whose name occurs in the
                  block but not earlier in the in-file part
  python tpu/build_train_masks.py --tok m-a-p/1.3B-100B-GatedDeltaNet-pure --name map --procs 32
"""
import argparse
import keyword
import os
import re
from multiprocessing import Pool

import numpy as np

KW = set(keyword.kwlist)
TOK = None


def words_of(pieces):
    """identifier words as (word, start, end) over token pieces (sentencepiece or byte-level space markers)."""
    txt = [p.replace("▁", " ").replace("Ġ", " ") for p in pieces]
    out, j, L = [], 0, len(txt)
    while j < L:
        t = txt[j]
        m = re.match(r"\s*([A-Za-z_]\w*)", t)
        if m and (j == 0 or t.startswith(" ") or not re.search(r"\w$", txt[j - 1])):
            w = m.group(1); k = j + 1
            while k < L and re.fullmatch(r"\w+", txt[k]):
                w += txt[k]; k += 1
            out.append((w, j, k)); j = k
        else:
            j += 1
    return out


def block_mask(pieces, first_in, kw=None):
    """uint8 mask of identifier tokens (all pieces of a non-keyword identifier) that start before first_in."""
    kw = KW if kw is None else kw
    bkm = np.zeros(len(pieces), np.uint8)
    for w, j, k in words_of(pieces):
        if j < first_in and w not in kw:
            bkm[j:min(k, first_in)] = 1
    return bkm


def init(tok):
    global TOK
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(tok)


def one(args):
    ids, msk = args
    pieces = TOK.convert_ids_to_tokens(ids.tolist())
    L = len(ids)
    first_in = int(np.argmax(msk)) if msk.any() else L
    bkm = block_mask(pieces, first_in)
    cw = np.zeros(L, np.uint8)
    W = words_of(pieces)
    blk = {w for w, j, _ in W if j < first_in and w not in KW}
    seen = set()
    for w, j, _ in W:
        if j >= first_in:
            if w in blk and w not in seen and w not in KW and msk[j]:
                cw[j] = 1
            seen.add(w)
    return bkm, cw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    base = os.path.expanduser(f"~/data/train_py/{a.name}")
    ids = np.load(base + ".ids.npy"); msk = np.load(base + ".mask.npy")
    with Pool(a.procs, initializer=init, initargs=(a.tok,)) as p:
        out = p.map(one, zip(ids, msk), chunksize=64)
    bkm = np.stack([o[0] for o in out]); cw = np.stack([o[1] for o in out])
    np.save(base + ".bkm.npy", bkm); np.save(base + ".cw.npy", cw)
    print(f"block identifier tokens per seq {bkm.sum(1).mean():.1f}; copy targets per seq {cw.sum(1).mean():.2f}; "
          f"share of in-file tokens {cw.sum() / msk.sum():.4f}")


if __name__ == "__main__":
    main()
