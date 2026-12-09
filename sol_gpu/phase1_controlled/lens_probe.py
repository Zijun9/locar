"""Training-free readout at the first name token (logit lens): does layer l already point at the rest of the name?

The trained bilinear probe (probe_callsite.py, ~400 training examples, 2x64x2048 weights) stays near chance at every
layer, even where the model itself copies the name 68% of the time, so it is too weak to say anything. Here each
layer's hidden state at the first name token goes through the model's own final norm and output layer, and the 8
candidates (target + 7 intervening defs, as in the probe) are scored by the logit of their next token after the
shared first token... i.e. the first token of the rest of each name. Accuracy per layer, with and without the def.
Usage: python lens_probe.py --model m-a-p/transformer_1.3B_baseline --tag transformer
"""
import os

import argparse
import json
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla  # noqa: F401

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
HIDDEN_DIR = os.path.expandvars("/scratch/$USER") + "/cs239/hidden"
OUT = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/probe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    norm, head = model.model.norm, model.lm_head
    recs = {}
    for l in open(DATA):
        r = json.loads(l)
        recs[r["id"]] = r

    def count(name, text):
        return len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text))

    def rest_tok(name):
        t = tok(name, add_special_tokens=False).input_ids
        return t[1] if len(t) > 1 else None

    out = {}
    for cond in ("def16", "nodef16"):
        hd = torch.load(f"{HIDDEN_DIR}/{args.tag}_first_{cond}.pt")
        rng = random.Random(0)
        n_layers = hd["h"].shape[1]
        hits = torch.zeros(n_layers)
        n = 0
        with torch.inference_mode():
            for k, i in enumerate(hd["ids"]):
                r = recs[i]
                once = [x for x in r["distractor_names"][:16] if count(x, r["prompts"]["def16"]) == 1 and rest_tok(x) is not None]
                tgt = rest_tok(r["name"])
                once = [x for x in once if rest_tok(x) != tgt]
                if len(once) < 7 or tgt is None:
                    continue
                cands = [tgt] + [rest_tok(x) for x in rng.sample(once, 7)]
                h = hd["h"][k].cuda().to(torch.bfloat16)  # [layers+1, d]
                # entries 0..L-1 are layer inputs (un-normed); the last entry is already after the final norm
                logits = torch.cat([head(norm(h[:-1])), head(h[-1:])]).float()[:, cands]  # [layers+1, 8]
                hits += (logits.argmax(-1) == 0).float().cpu()
                n += 1
        out[cond] = {"n": n, "acc_per_layer": (hits / n).tolist()}
        print(args.tag, cond, n, " ".join(f"{a:.2f}" for a in (hits / n).tolist()), flush=True)
    json.dump({"model": args.model, **out}, open(f"{OUT}/{args.tag}_lens.json", "w"), indent=1)


if __name__ == "__main__":
    main()
