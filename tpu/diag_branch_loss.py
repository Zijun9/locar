"""Held-out loss of a trained branch vs the base model (CPU fp32, training path). On the last --n sequences of the
training data (never trained on): mean NLL over in-file tokens, and over in-file identifier tokens whose identifier
also appears in the cross-file block (copy targets) vs not. Also checks the eval (static KV) path against the
training path on one sequence: max |logit difference| of the last position.
  PJRT_DEVICE=CPU python tpu/diag_branch_loss.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --ckpt ... --layer 17
"""
import argparse
import os
import re

import numpy as np
import torch

import attn_branch
import fla_torch as FT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--kind", default="branch")
    ap.add_argument("--data", default=os.path.expanduser("~/data/train_py/map"))
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--restrict", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    FT.patch_fla()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    ids = np.load(a.data + ".ids.npy", mmap_mode="r")[-a.n:]
    msk = np.load(a.data + ".mask.npy", mmap_mode="r")[-a.n:]

    bk = np.load(a.data + ".bkm.npy", mmap_mode="r")[-a.n:] if a.restrict else None

    def nll(x, s=None):
        FT.CTX.clear()
        if bk is not None:
            FT.CTX["bkm"] = torch.tensor(np.array(bk[s]), dtype=torch.bool)[None]
        with torch.no_grad():
            lg = model(x[None]).logits[0].float()
        return -torch.log_softmax(lg[:-1], -1).gather(-1, x[1:, None])[:, 0]

    rows = []
    for s in range(a.n):
        x = torch.tensor(np.array(ids[s]), dtype=torch.long)
        m = torch.tensor(np.array(msk[s]), dtype=torch.bool)[1:]
        pieces = tok.convert_ids_to_tokens(x.tolist())
        blk = set(re.findall(r"[A-Za-z_]\w*", tok.decode(x[~torch.tensor(np.array(msk[s]), dtype=torch.bool)].tolist())))
        # identifier start tokens in the in-file part whose word appears in the block
        words, cur = [], None
        txt = [p.replace("▁", " ").replace("Ġ", " ") for p in pieces]
        cp = torch.zeros(len(pieces) - 1, dtype=torch.bool)
        for j in range(1, len(pieces)):
            t = txt[j]
            if re.match(r"\s*[A-Za-z_]", t) and (t.startswith(" ") or not re.search(r"\w$", txt[j - 1])):
                w = re.match(r"\s*([A-Za-z_]\w*)", t).group(1)
                k = j + 1
                while k < len(pieces) and re.fullmatch(r"\w+", txt[k]):
                    w += txt[k]; k += 1
                if w in blk and m[j - 1]:
                    cp[j - 1] = True
        rows.append((x, m, cp))
    base = [nll(x, s) for s, (x, _, _) in enumerate(rows)]
    attn_branch.attach(model, a.layer, a.kind, torch.load(a.ckpt, map_location="cpu"), restrict=a.restrict)
    new = [nll(x, s) for s, (x, _, _) in enumerate(rows)]
    agg = lambda L, sel: float(torch.cat([l[s] for l, s in zip(L, sel)]).mean())
    msel = [m for _, m, _ in rows]; csel = [c for _, _, c in rows]; osel = [m & ~c for _, m, c in rows]
    print(f"n={a.n} in-file tokens: base {agg(base, msel):.4f} branch {agg(new, msel):.4f}")
    print(f"copy-target identifier starts ({int(sum(c.sum() for c in csel))}): base {agg(base, csel):.4f} branch {agg(new, csel):.4f}")
    print(f"other in-file tokens: base {agg(base, osel):.4f} branch {agg(new, osel):.4f}")
    # eval-path check: static prefill (CTX kv) vs training path, last-position logits
    x = rows[0][0][:512]
    FT.CTX.clear()
    if bk is not None:
        FT.CTX["bkm"] = torch.tensor(np.array(bk[0][:512]), dtype=torch.bool)[None]
    with torch.no_grad():
        l_train = model(x[None]).logits[0, -1].float()
    FT.CTX.clear(); FT.CTX.update(valid_len=torch.tensor([len(x)]), positions=torch.arange(len(x)), kv={}, kv_len=len(x) + 64)
    if bk is not None:
        FT.CTX["bkm"] = torch.nn.functional.pad(torch.tensor(np.array(bk[0][:512]), dtype=torch.bool), (0, 64))[None]
    with torch.no_grad():
        l_eval = model(x[None], use_cache=True).logits[0, -1].float()
    FT.CTX.clear()
    print(f"eval vs training path, last logits max |diff| = {float((l_train - l_eval).abs().max()):.3e}")


if __name__ == "__main__":
    main()
