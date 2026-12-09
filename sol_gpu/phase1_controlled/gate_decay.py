"""How much does each layer's forget gate shrink the state over the inserted span? (no training)

For GDN-family layers the per-token log decay is  g = -exp(A_log) * softplus(a_proj(x) + dt_bias)  (one per head);
for GLA it is  logsigmoid(gk_proj(x)) / gate_logit_normalizer  (one per head and key channel).
Summing g over the inserted span gives log of the factor by which whatever was in the state right after the target
definition has been shrunk by the gates alone (DeltaNet has no forget gate, so it is not included).
Spans compared at K=32: real definitions (def32), real comments (cmt32), one repeated comment line (rep32),
all the same token count.

Per layer we report the retention of the slowest channel (max over heads/channels of exp(sum g)) and the median.
Usage: python gate_decay.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla  # noqa: F401

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
FILLER = os.path.expandvars("/scratch/$USER") + "/cs239/data/filler.jsonl"
OUT = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/gate_decay"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()

    rec = {}
    hooks = []
    layers = []
    for i, layer in enumerate(model.model.layers):
        m = layer.attn
        if hasattr(m, "A_log") and hasattr(m, "a_proj"):  # GatedDeltaNet
            def h(mod, inp, out, i=i, m=m):
                rec[i] = (-m.A_log.float().exp() * F.softplus(out.float() + m.dt_bias.float()))[0]  # [T, H]
            hooks.append(m.a_proj.register_forward_hook(h)); layers.append(i)
        elif hasattr(m, "gk_proj"):  # GLA
            def h(mod, inp, out, i=i, m=m):
                rec[i] = (F.logsigmoid(out.float()) / m.gate_logit_normalizer)[0]  # [T, H*K]
            hooks.append(m.gk_proj.register_forward_hook(h)); layers.append(i)

    recs = [json.loads(l) for l, _ in zip(open(DATA), range(args.limit))]
    fill = [json.loads(l) for l, _ in zip(open(FILLER), range(args.limit))]
    sums = {c: {i: [] for i in layers} for c in ("def32", "cmt32", "rep32")}
    spans = {c: [] for c in sums}
    with torch.inference_mode():
        for r, f in zip(recs, fill):
            infile = r["prompts"]["nodef0"]
            tgt_len = len(r["prompts"]["def0"]) - len(infile)
            for c in sums:
                prompt = r["prompts"][c] if c in r["prompts"] else f["prompts"][c]
                start_c, end_c = tgt_len, len(prompt) - len(infile)
                enc = tok(prompt, return_offsets_mapping=True)
                offs = enc.offset_mapping
                s = next(j for j, (a, b) in enumerate(offs) if a >= start_c and j > 0)
                e = next(j for j, (a, b) in enumerate(offs) if a >= end_c and j > 0)
                rec.clear()
                model(torch.tensor([enc.input_ids], device="cuda"), use_cache=False)
                spans[c].append(e - s)
                for i in layers:
                    sums[c][i].append(rec[i][s:e].sum(0).cpu())  # per channel log retention over the span
    out = {"model": args.model, "layers": layers, "n": len(recs),
           "span_tokens": {c: sum(v) / len(v) for c, v in spans.items()}, "per_layer": {}}
    for c in sums:
        out["per_layer"][c] = []
        for i in layers:
            S = torch.stack(sums[c][i])  # [N, channels], log retention
            per_ex_max = S.max(1).values  # slowest channel per example
            out["per_layer"][c].append({
                "layer": i,
                "log10_slowest": (per_ex_max / 2.302585).median().item(),
                "log10_median_channel": (S.median(1).values / 2.302585).median().item(),
                "frac_channels_above_1pct": (S > -4.605).float().mean().item(),
            })
    json.dump(out, open(f"{OUT}/{args.tag}.json", "w"), indent=1)
    for c in sums:
        print(args.tag, c, "span", round(out["span_tokens"][c]), " ".join(
            f"L{x['layer']}:{x['log10_slowest']:.1f}" for x in out["per_layer"][c]))


if __name__ == "__main__":
    main()
