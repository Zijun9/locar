"""Is GLA's (and GDN's) loss over the inserted span caused by the forget gates (decay) or by what gets written (pile-up)?

On the 32-def prompt (and the 32 repeated-line prompt), run in three segments with the cache:
  [BOS + target def] -> [inserted span] -> [current file + call + name, teacher-forced]
  natural    : as is
  decay_only : the state after the span is replaced by (state right after the target def) x (the decay the gates applied
               over the span in the natural run); i.e. keep the forgetting, drop everything the span wrote
  no_decay   : during the span the gates are forced open (no forgetting), the span still writes
Linear layers' recurrent states only (GLA has no short conv; for GDN the conv cache is kept from the natural run).
Prefix / full metrics as everywhere else. Usage: python decay_test.py --model m-a-p/1.3B-100B-GLA-pure --tag gla
"""
import os
import argparse
import json

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla  # noqa: F401
from eval_controlled import continues_identifier
from mask_hybrid import _clone

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
FILLER = os.path.expandvars("/scratch/$USER") + "/cs239/data/filler.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    layers = model.model.layers
    gla = hasattr(layers[0].attn, "gk_proj")
    lin = [i for i, l in enumerate(layers) if hasattr(l.attn, "gk_proj") or hasattr(l.attn, "A_log")]
    ctl = {"mode": None, "logsum": {}}

    def hook(i):
        a = layers[i].attn

        def f(mod, inp, out):
            if ctl["mode"] == "open":
                return torch.full_like(out, 30.0 if gla else -30.0)
            if ctl["mode"] == "record":
                g = (F.logsigmoid(out.float()) / a.gate_logit_normalizer) if gla else \
                    (-a.A_log.float().exp() * F.softplus(out.float() + a.dt_bias.float()))
                ctl["logsum"][i] = g[0].sum(0)  # gla: [H*K]; gdn: [H]
            return None
        return f
    for i in lin:
        (layers[i].attn.gk_proj if gla else layers[i].attn.a_proj).register_forward_hook(hook(i))

    fill = {json.loads(l)["id"]: json.loads(l) for l in open(FILLER)}
    tot = {}
    n = 0
    with torch.inference_mode():
        for l, _ in zip(open(DATA), range(args.limit)):
            r = json.loads(l)
            p = r["prompts"]
            infile = p["nodef0"]
            tgt_len = len(p["def0"]) - len(infile)
            for cond, prompt in (("def32", p["def32"]), ("rep32", fill[r["id"]]["prompts"]["rep32"])):
                span_end = len(prompt) - len(infile)
                enc = tok(prompt + r["name"], return_offsets_mapping=True)
                offs = enc.offset_mapping
                first = [j for j, (a, b) in enumerate(offs) if b > len(prompt)][0]
                c1 = next(j for j, (a, b) in enumerate(offs) if a >= tgt_len and j > 0)
                c2 = next(j for j, (a, b) in enumerate(offs) if a >= span_end and j > 0)
                ids = torch.tensor([enc.input_ids], device="cuda")
                gold = enc.input_ids[first:]
                for var in ("natural", "decay_only", "no_decay"):
                    o1 = model(ids[:, :c1], use_cache=True); pkv = o1.past_key_values
                    s1 = {i: _clone(pkv.layers[i].state["recurrent_state"]) for i in lin}
                    ctl["mode"] = "open" if var == "no_decay" else ("record" if var == "decay_only" else None)
                    o2 = model(ids[:, c1:c2], past_key_values=pkv, use_cache=True)
                    ctl["mode"] = None
                    if var == "decay_only":
                        for i in lin:
                            S = s1[i]  # [1, H, V, K]
                            ls = ctl["logsum"][i]
                            if gla:
                                D = ls.view(S.shape[1], S.shape[3]).exp()[None, :, None, :]
                            else:
                                D = ls.exp()[None, :, None, None]
                            pkv.layers[i].state["recurrent_state"] = (S.float() * D).to(S.dtype)
                    o3 = model(ids[:, c2:], past_key_values=pkv, use_cache=True)
                    pred = o3.logits[0, first - 1 - c2:].argmax(-1).tolist()
                    match = [a == b for a, b in zip(pred[: len(gold)], gold)]
                    ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                    t = tot.setdefault(f"{cond}_{var}", [0, 0, 0])
                    t[0] += all(match[1:]) and ended; t[1] += all(match) and ended; t[2] += 1
            n += 1
            if n % 50 == 0:
                print(f"[{args.tag}] {n}", flush=True)
    res = {k: {"prefix": v[0] / v[2], "full": v[1] / v[2], "n": v[2]} for k, v in tot.items()}
    json.dump({"model": args.model, "acc": res}, open(os.path.expanduser("~") + f"/project/sol_gpu/results/phase1_controlled/state_probe/{args.tag}_decay_test.json", "w"), indent=1)
    for k, v in res.items():
        print(k, f"prefix {100*v['prefix']:.1f} full {100*v['full']:.1f} n {v['n']}")


if __name__ == "__main__":
    main()
