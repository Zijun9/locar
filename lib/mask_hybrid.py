"""Table 5: in the hybrids, which kind of layer carries the name? Cells are accuracy at 4 defs and at 32 defs.

  none        normal run (fed in two segments with the cache, to match the others)
  attn_nodef  attention layers cannot attend to the target definition tokens
  clear       right after the target definition, zero every linear layer's recurrent state and short-conv cache
  both        attn_nodef + clear (should be close to the no-definition baseline)
  rand_mask   attention cannot attend to a random span of the same length inside the intervening defs
              (control for attn_nodef; the span never touches the current file)

Every condition is fed in three segments with the cache: BOS, the target def, the rest. For clear/both the linear
layers' state is reset to the state right after BOS (not to zero), so only the target def is removed from it.

Scoring is the same teacher-forced exact match as eval_controlled.py (prefix and full).
Usage: python mask_hybrid.py --model m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1 --tag gdn_h3
"""

import argparse
import json
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla  # noqa: F401
import flash_attn as shim  # our SDPA shim (lib/shims/flash_attn), has the BLOCK switch

from eval_controlled import continues_identifier

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
OUT = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/mask"
CONDS = ["none", "attn_nodef", "clear", "both", "rand_mask"]


def _clone(v):
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return tuple(_clone(x) for x in v)
    return v.clone()


def snapshot_linear_state(pkv):
    return {i: {k: _clone(layer.state[k]) for k in ("recurrent_state", "conv_state")}
            for i, layer in enumerate(pkv.layers)
            if getattr(layer, "state", None) and layer.state.get("recurrent_state") is not None}


def restore_linear_state(pkv, snap):
    for i, st in snap.items():
        for k, v in st.items():
            pkv.layers[i].state[k] = _clone(v)


def score(model, tok, ids, first, gold, cut, block, clear):
    shim.BLOCK = block
    try:
        out0 = model(ids[:, :1], use_cache=True)  # BOS alone
        pkv = out0.past_key_values
        snap = snapshot_linear_state(pkv) if clear else None
        out1 = model(ids[:, 1:cut], past_key_values=pkv, use_cache=True)
        if clear:
            restore_linear_state(pkv, snap)
        out2 = model(ids[:, cut:], past_key_values=pkv, use_cache=True)
    finally:
        shim.BLOCK = None
    logits = torch.cat([out1.logits[0, -1:], out2.logits[0]], 0).float()  # predictions for positions cut..end
    pred = logits[first - cut:].argmax(-1).tolist()
    match = [p == g for p, g in zip(pred[: len(gold)], gold)]
    ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
    return {"full": all(match) and ended, "prefix": all(match[1:]) and ended}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=400)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    rng = random.Random(0)
    recs = [json.loads(l) for l in open(DATA)][: args.limit]
    with open(f"{OUT}/{args.tag}.jsonl", "w") as fout, torch.inference_mode():
        for n, r in enumerate(recs):
            name = r["name"]
            tgt_chars = len(r["prompts"]["def0"]) - len(r["prompts"]["nodef0"])
            row = {"id": r["id"]}
            for k in (4, 32):
                prompt = r["prompts"][f"def{k}"]
                enc = tok(prompt + name, return_offsets_mapping=True)
                first = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > len(prompt)][0]
                cut = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > tgt_chars][0]  # first token after target def
                ids = torch.tensor([enc.input_ids], device="cuda")
                gold = enc.input_ids[first:]
                L = cut - 1  # target def tokens are positions 1..cut-1 (0 is BOS)
                cur_char = len(prompt) - len(r["prompts"]["nodef0"])  # current-file block starts here
                infile_tok = next(j for j, (a, b) in enumerate(enc.offset_mapping) if a >= cur_char and j > 0)
                rs = rng.randrange(cut, infile_tok - L + 1) if infile_tok - L >= cut else None
                blocks = {"none": None, "attn_nodef": (1, cut), "clear": None, "both": (1, cut),
                          "rand_mask": None if rs is None else (rs, rs + L)}
                for c in CONDS:
                    if c == "rand_mask" and rs is None:
                        continue  # intervening defs shorter than the target def (only possible at k=4)
                    row[f"{c}_{k}"] = score(model, tok, ids, first, gold, cut, blocks[c], c in ("clear", "both"))
            fout.write(json.dumps(row) + "\n")
            if n % 50 == 0:
                print(f"[{args.tag}] {n}/{len(recs)}", flush=True)
    rows = [json.loads(l) for l in open(f"{OUT}/{args.tag}.jsonl")]
    summ = {}
    for c in CONDS:
        for k in (4, 32):
            v = [r[f"{c}_{k}"] for r in rows if f"{c}_{k}" in r]
            summ[f"{c}_{k}"] = {m: sum(x[m] for x in v) / len(v) for m in ("prefix", "full")}
            summ[f"{c}_{k}"]["n"] = len(v)
    json.dump({"model": args.model, "n": len(rows), "acc": summ}, open(f"{OUT}/{args.tag}_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
