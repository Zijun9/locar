"""Figure A without training: when does the name stop being readable from each GDN layer's state?

For each def16 example, take the query q and the gate input x that layer l uses at the first name token (where m-a-p
models retrieve the rest of the name). At every checkpoint t (after the target def, after each intervening def, and at
the call) read the state S_t the way the layer itself would at the call:  o = o_proj(o_norm(scale * S_t q, g_proj(x))),
and push that single-layer output through the model's output layer (direct logit attribution: lm_head(o * final_norm.w)).
The 8 candidates (target + 7 intervening defs, all defined before checkpoint 'after def 7') are scored by the logit of
the first token of the rest of their name. Accuracy per (layer, checkpoint); chance 1/8. Same thing on the no-def prompt
at the call as a control. Only the direct path of one layer is read, so absolute numbers are low; compare over time.
Usage: python state_lens.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --limit 400
"""

import argparse
import json
import os
import random
import re

import torch
import torch.nn.functional as F
from einops import rearrange
from transformers import AutoModelForCausalLM, AutoTokenizer

import state_probe as sp  # installs the q-recording wrapper

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled_big.jsonl"
OUT = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/state_probe"


def count(name, text):
    return len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=400)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    layers = model.model.layers
    lin = [i for i, l in enumerate(layers) if hasattr(l.attn, "A_log")]
    W = model.lm_head.weight
    nw = model.model.norm.weight
    xin = {}  # layer input at the last position (the first name token), for the output gate

    def pre(i):
        def f(mod, args_, kwargs):
            h = args_[0] if args_ else kwargs.get("hidden_states")
            xin[i] = h[0, -1].detach()
        return f
    for i in lin:
        layers[i].attn.register_forward_pre_hook(pre(i), with_kwargs=True)

    def rest_tok(name):
        t = tok(name, add_special_tokens=False).input_ids
        return t[1] if len(t) > 1 else None

    def readout(i, S, q, x):
        a = layers[i].attn
        o = torch.einsum("hvk,hk->hv", S, q) * (q.shape[-1] ** -0.5)
        g = rearrange(a.g_proj(x.unsqueeze(0)), "b (h d) -> b h d", d=a.head_v_dim)
        o = a.o_norm(o.unsqueeze(0).to(x.dtype), g)
        o = a.o_proj(rearrange(o, "b h d -> b (h d)"))[0]
        return (o * nw) @ W.T  # [vocab]

    rng = random.Random(0)
    T = 18
    hits = torch.zeros(len(lin), T)
    keep = torch.zeros(len(lin), T)  # cosine of S_t q with S_0 q (how much of the right-after-def readout survives)
    hits_nodef = torch.zeros(len(lin))
    n = 0
    with torch.inference_mode():
        for l, _ in zip(open(DATA), range(args.limit * 3)):
            if n >= args.limit:
                break
            r = json.loads(l)
            name, dn = r["name"], r["distractor_names"][:16]
            tgt = rest_tok(name)
            cands_n = dn[:7]
            ct = [rest_tok(c) for c in cands_n]
            if tgt is None or None in ct or tgt in ct or len(set(ct)) < 7:
                continue
            cands = [tgt] + ct  # label 0
            res = {}
            for cond in ("def16", "nodef16"):
                prompt = r["prompts"][cond]
                enc = tok(prompt + name, return_offsets_mapping=True)
                offs = enc.offset_mapping
                first = [j for j, (a, b) in enumerate(offs) if b > len(prompt)][0]
                ids = torch.tensor([enc.input_ids[: first + 1]], device="cuda")
                sp._REC["on"], sp._REC["qs"] = True, []
                model(ids, use_cache=False)
                sp._REC["on"] = False
                qs = [F.normalize(q[0, -1].float(), dim=-1) for q in sp._REC["qs"]]
                xs = {i: xin[i] for i in lin}
                if cond == "nodef16":
                    o = model(ids, use_cache=True)
                    for qi, i in enumerate(lin):
                        S = o.past_key_values.layers[i].state["recurrent_state"][0].float()
                        hits_nodef[qi] += (readout(i, S, qs[qi], xs[i])[cands].argmax() == 0).item()
                    continue
                starts, p = [], prompt.find("\n\n# Path: ")
                while p != -1:
                    starts.append(p + 2)
                    p = prompt.find("\n\n# Path: ", p + 1)
                if len(starts) != 17:
                    break
                cuts = [next(j for j, (a, b) in enumerate(offs) if a >= s and j > 0) for s in starts] + [first + 1]
                pkv, prev, base = None, 0, {}
                for t, c in enumerate(cuts):
                    o = model(ids[:, prev:c], past_key_values=pkv, use_cache=True)
                    pkv, prev = o.past_key_values, c
                    for qi, i in enumerate(lin):
                        S = pkv.layers[i].state["recurrent_state"][0].float()
                        res[(qi, t)] = (readout(i, S, qs[qi], xs[i])[cands].argmax() == 0).item()
                        v = torch.einsum("hvk,hk->hv", S, qs[qi]).flatten()
                        if t == 0:
                            base[qi] = v
                        res[("keep", qi, t)] = F.cosine_similarity(v, base[qi], dim=0).item()
            else:
                for k, v in res.items():
                    if k[0] == "keep":
                        keep[k[1], k[2]] += v
                    else:
                        hits[k[0], k[1]] += v
                n += 1
                if n % 50 == 0:
                    print(f"[{args.tag}] {n}", flush=True)
    acc = (hits / n).tolist()
    labels = ["after target"] + [f"after def {k}" for k in range(1, 17)] + ["call"]
    json.dump({"model": args.model, "n": n, "linear_layers": lin, "checkpoints": labels, "acc": acc,
               "nodef_call_acc": (hits_nodef / n).tolist(), "retention_cos": (keep / n).tolist(), "note": "candidates = target + defs 1..7; compare from 'after def 7'"},
              open(f"{OUT}/{args.tag}_lens.json", "w"), indent=1)
    for qi, i in enumerate(lin):
        print(f"L{i:2d} " + " ".join(f"{a:.2f}" for a in acc[qi][7:]) + f" | nodef {hits_nodef[qi]/n:.2f}")


if __name__ == "__main__":
    main()
