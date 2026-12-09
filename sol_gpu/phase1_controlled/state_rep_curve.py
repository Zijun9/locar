"""Fig A follow-up: does the readout keep fading with content but level off with a repeated line?

16-def prompt vs the same prompt with every intervening def replaced by a repeated comment line of the same token count
(no headers). For each linear layer: cosine(S_t q, S_0 q) at every checkpoint, q = the layer's query at the first name
token of that prompt. Usage: python state_rep_curve.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn
"""
import os
import argparse
import json
import re

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import state_probe as sp

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
REPEAT = "# --------------------------------------------------------------\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    lin = [i for i, l in enumerate(model.model.layers) if hasattr(l.attn, "A_log")]
    acc = {v: torch.zeros(len(lin), 18) for v in ("defs", "rep")}
    n = 0
    with torch.inference_mode():
        for l, _ in zip(open(DATA), range(args.limit)):
            r = json.loads(l)
            p = r["prompts"]
            infile = p["nodef0"]
            tgt = p["def0"][: len(p["def0"]) - len(infile)]
            mid = p["nodef16"][: len(p["nodef16"]) - len(infile)]
            blocks = [b for b in re.split(r"(?m)^(?=# Path: )", mid) if b]
            if len(blocks) != 16:
                continue
            reps = []
            for b in blocks:
                nt, rep, k = len(tok(b, add_special_tokens=False).input_ids), "", 0
                while k < nt:
                    rep += REPEAT
                    k = len(tok(rep, add_special_tokens=False).input_ids)
                reps.append(rep + "\n")
            for v, items in (("defs", blocks), ("rep", reps)):
                ends, pos = [len(tgt)], len(tgt)
                for it in items:
                    pos += len(it); ends.append(pos)
                prompt = tgt + "".join(items) + infile
                enc = tok(prompt + r["name"], return_offsets_mapping=True)
                offs = enc.offset_mapping
                fpos = [j for j, (a, b) in enumerate(offs) if b > len(prompt)][0]
                ids = torch.tensor([enc.input_ids[: fpos + 1]], device="cuda")
                cuts = [next(j for j, (a, b) in enumerate(offs) if a >= e and j > 0) for e in ends] + [fpos + 1]
                sp._REC["on"], sp._REC["qs"] = True, []
                model(ids, use_cache=False)
                sp._REC["on"] = False
                qs = [F.normalize(q[0, -1].float(), dim=-1) for q in sp._REC["qs"]]
                pkv, prev, base = None, 0, None
                for t, c in enumerate(cuts):
                    o = model(ids[:, prev:c], past_key_values=pkv, use_cache=True)
                    pkv, prev = o.past_key_values, c
                    rd = [torch.einsum("hvk,hk->hv", pkv.layers[i].state["recurrent_state"][0].float(), qs[qi]).flatten()
                          for qi, i in enumerate(lin)]
                    if t == 0:
                        base = rd
                    for qi in range(len(lin)):
                        acc[v][qi, t] += F.cosine_similarity(rd[qi], base[qi], dim=0).item()
            n += 1
    out = {"model": args.model, "n": n, "linear_layers": lin, "defs": (acc["defs"] / n).tolist(), "rep": (acc["rep"] / n).tolist(),
           "checkpoints": ["after target"] + [f"after item {k}" for k in range(1, 17)] + ["call"]}
    json.dump(out, open(os.path.expanduser("~") + f"/project/sol_gpu/results/phase1_controlled/state_probe/{args.tag}_rep_curve.json", "w"), indent=1)
    for v in ("defs", "rep"):
        m = (acc[v] / n).mean(0)
        print(v, "mean over layers:", " ".join(f"{x:.2f}" for x in m.tolist()))


if __name__ == "__main__":
    main()
