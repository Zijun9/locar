"""Fig A follow-up: is the big loss at the first inserted definition caused by its content or by the file switch?

On the 16-def prompt, the first item after the target def is replaced by
  orig     the original block ("# Path: ..." header + definition)
  nopath   the same definition without the "# Path:" header line
  rep      one fixed comment line repeated to the same token count (almost no content, no header)
For each linear layer, retention = cosine(S_1 q, S_0 q): S_0 = state right after the target def, S_1 = right after the
first item, q = the layer's query at the first name token of that same prompt. Also reported at the call.
Usage: python state_first_item.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --limit 300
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
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    lin = [i for i, l in enumerate(model.model.layers) if hasattr(l.attn, "A_log")]
    V = ("orig", "nopath", "rep")
    s1 = {v: torch.zeros(len(lin)) for v in V}
    sc = {v: torch.zeros(len(lin)) for v in V}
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
            first = blocks[0]
            body = first.split("\n", 1)[1]
            nt = len(tok(first, add_special_tokens=False).input_ids)
            rep, k = "", 0
            while k < nt:
                rep += REPEAT
                k = len(tok(rep, add_special_tokens=False).input_ids)
            rep += "\n"
            items = {"orig": first, "nopath": body, "rep": rep}
            for v in V:
                pre = tgt + items[v]
                prompt = pre + "".join(blocks[1:]) + infile
                enc = tok(prompt + r["name"], return_offsets_mapping=True)
                offs = enc.offset_mapping
                fpos = [j for j, (a, b) in enumerate(offs) if b > len(prompt)][0]
                ids = torch.tensor([enc.input_ids[: fpos + 1]], device="cuda")
                c0 = next(j for j, (a, b) in enumerate(offs) if a >= len(tgt) and j > 0)
                c1 = next(j for j, (a, b) in enumerate(offs) if a >= len(pre) and j > 0)
                sp._REC["on"], sp._REC["qs"] = True, []
                model(ids, use_cache=False)
                sp._REC["on"] = False
                qs = [F.normalize(q[0, -1].float(), dim=-1) for q in sp._REC["qs"]]
                pkv, prev, reads = None, 0, []
                for c in (c0, c1, fpos + 1):
                    o = model(ids[:, prev:c], past_key_values=pkv, use_cache=True)
                    pkv, prev = o.past_key_values, c
                    reads.append([torch.einsum("hvk,hk->hv", pkv.layers[i].state["recurrent_state"][0].float(), qs[qi]).flatten()
                                  for qi, i in enumerate(lin)])
                for qi in range(len(lin)):
                    s1[v][qi] += F.cosine_similarity(reads[1][qi], reads[0][qi], dim=0).item()
                    sc[v][qi] += F.cosine_similarity(reads[2][qi], reads[0][qi], dim=0).item()
            n += 1
    res = {"model": args.model, "n": n, "linear_layers": lin,
           "after_first_item": {v: (s1[v] / n).tolist() for v in V}, "at_call": {v: (sc[v] / n).tolist() for v in V}}
    json.dump(res, open(os.path.expanduser("~") + f"/project/sol_gpu/results/phase1_controlled/state_probe/{args.tag}_first_item.json", "w"), indent=1)
    print("n", n)
    for v in V:
        a = s1[v] / n
        print(f"{v:7s} after first item: mean {a.mean():.3f} | " + " ".join(f"{x:.2f}" for x in a.tolist()))
    for v in V:
        print(f"{v:7s} at call: mean {(sc[v]/n).mean():.3f}")


if __name__ == "__main__":
    main()
