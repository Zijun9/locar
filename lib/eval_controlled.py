"""Score one model on the controlled RepoBench prompts (built by build_data.py).

For each prompt we feed  <prompt><identifier>  once and read greedy predictions with teacher forcing.
This equals greedy decoding as long as the model is right, so:
  full    = every identifier token is the argmax, and the token after it does not continue the identifier
  prefix  = same, but the first identifier token is given (pure copying of the rest)
  logprob = sum of log p over the identifier tokens
For def16 / nodef16 we also save every layer's hidden state at the token before the identifier (call-site probe).
For sim1 / sim3 prompts where the prefix metric fails, we greedy-decode the rest of the name (first token given,
as in the prefix metric) to see whether the model wrote a look-alike (table 3).
Note: full/prefix score the canonical tokenization of the name, so they are a lower bound on greedy string match
(about 1 in 300 failures is the right string spelled with other tokens).

Usage: python eval_controlled.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn
"""

import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if not os.environ.get("NO_FLA"):  # NO_FLA=1 for non-fla models (fla also registers its own "mamba2" class)
    import fla  # noqa: F401  registers fla model types

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
OUT = os.path.expanduser("~") + "/project/results/controlled"
HIDDEN_DIR = os.path.expandvars("/scratch/$USER") + "/cs239/hidden"
HIDDEN_CONDS = ("def16", "nodef16")
IDENT_CHAR = re.compile(r"[A-Za-z0-9_]")


def continues_identifier(piece):
    # sentencepiece (m-a-p): "▁xxx" starts with a space -> identifier ended; "<0x..>" byte tokens are never identifier chars
    # byte-level BPE (Granite): "Ġ" = space, "Ċ" = newline, "ĉ" = tab
    if piece.startswith(("▁", "<0x", "Ġ", "Ċ", "ĉ")) or piece in ("</s>", "<s>", "<|end_of_text|>"):
        return False
    return bool(IDENT_CHAR.match(piece[:1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--conds", default=None, help="comma list of conditions to run (default: all)")
    ap.add_argument("--data", default=DATA, help="prompt file (default: controlled.jsonl; filler.jsonl for extra fillers)")
    args = ap.parse_args()
    only = set(args.conds.split(",")) if args.conds else None

    if args.model == "nv_hybrid":  # NVIDIA Mamba-2-Hybrid 8B, loaded from the Megatron checkpoint (nv_hybrid.py)
        import nv_hybrid
        tok = AutoTokenizer.from_pretrained(os.path.expandvars("/scratch/$USER") + "/cs239/nv_hf/gpt3-8b")
        model = nv_hybrid.load()
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    if model.config.model_type == "mamba2":  # NVIDIA Mamba-2 8B (HF conversion): group-wise gated norm
        import mamba2_patch
        print("patched gated norms:", mamba2_patch.apply(model), flush=True)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(HIDDEN_DIR, exist_ok=True)

    recs = [json.loads(l) for l in open(args.data)]
    if args.limit:
        recs = recs[: args.limit]
    hidden = {c: [] for c in HIDDEN_CONDS}
    hidden_ids = []
    t0 = time.time()
    out_path = f"{OUT}/{args.tag}.jsonl"
    with open(out_path, "w") as fout, torch.inference_mode():
        for n, r in enumerate(recs):
            name = r["name"]
            row = {"id": r["id"], "name": name, "repo": r["repo"], "sim_names": r["sim_names"]}
            for cond, prompt in r["prompts"].items():
                if only and cond not in only:
                    continue
                enc = tok(prompt + name, return_offsets_mapping=True)
                s0 = len(prompt)
                span = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > s0]
                first = span[0]
                ids = torch.tensor([enc.input_ids], device="cuda")
                want_h = cond in HIDDEN_CONDS
                out = model(ids, output_hidden_states=want_h, use_cache=False)
                logits = out.logits[0].float()
                # predictions for the identifier tokens and the token right after it
                pred = logits[first - 1:].argmax(-1).tolist()
                gold = enc.input_ids[first:]
                logp = torch.log_softmax(logits[first - 1:-1], -1)
                lp = logp[torch.arange(len(gold)), torch.tensor(gold, device="cuda")].tolist()
                match = [p == g for p, g in zip(pred[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                res = {
                    "full": all(match) and ended,
                    "prefix": all(match[1:]) and ended,
                    "logprob": sum(lp),
                    "logprob_rest": sum(lp[1:]),
                    "first_tok": match[0],
                    "ntok": len(gold),
                    "len": first,
                }
                if want_h:
                    # [layers+1, d] at the token before the identifier
                    hidden[cond].append(torch.stack([h[0, first - 1] for h in out.hidden_states]).half().cpu())
                if cond in ("sim1", "sim3") and not res["prefix"]:
                    ctx = ids[:, : first + 1]  # first name token given, as in the prefix metric
                    g = model.generate(ctx, attention_mask=torch.ones_like(ctx), max_new_tokens=len(gold) + 6,
                                       do_sample=False, pad_token_id=tok.eos_token_id)
                    txt = tok.decode(g[0, first:], skip_special_tokens=True).lstrip()
                    res["wrote"] = re.match(r"[A-Za-z0-9_]*", txt).group(0)
                row[cond] = res
            hidden_ids.append(r["id"])
            fout.write(json.dumps(row) + "\n")
            if n % 50 == 0:
                print(f"[{args.tag}] {n}/{len(recs)}  {time.time() - t0:.0f}s", flush=True)
    for c in HIDDEN_CONDS:
        if not hidden[c]:
            continue
        torch.save({"ids": hidden_ids, "h": torch.stack(hidden[c])}, f"{HIDDEN_DIR}/{args.tag}_{c}.pt")
    print(f"[{args.tag}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
