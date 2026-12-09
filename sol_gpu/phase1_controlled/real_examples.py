"""Greedy completions (first name token given, as in the prefix metric) for real 32-def examples where the Transformer
and GDN 3:1 are right but GDN and DeltaNet are wrong. Writes /scratch/$USER/cs239/tmp/real_examples.json"""
import os
import json, re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import fla  # noqa
ids = json.load(open(os.path.expandvars("/scratch/$USER") + "/cs239/tmp/real_ids.json"))[:20]
recs = {}
for l in open(os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"):
    r = json.loads(l)
    if r["id"] in ids: recs[r["id"]] = r
M = {"Transformer": "m-a-p/transformer_1.3B_baseline", "GDN 3-1": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1",
     "GDN": "m-a-p/1.3B-100B-GatedDeltaNet-pure", "DeltaNet": "m-a-p/1.3B-100B-DeltaNet-pure", "GLA": "m-a-p/1.3B-100B-GLA-pure"}
out = {i: {} for i in ids}
for lab, mid in M.items():
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).cuda().eval()
    with torch.inference_mode():
        for i in ids:
            r = recs[i]; prompt = r["prompts"]["def32"]
            enc = tok(prompt + r["name"], return_offsets_mapping=True)
            first = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > len(prompt)][0]
            ctx = torch.tensor([enc.input_ids[: first + 1]], device="cuda")
            g = model.generate(ctx, attention_mask=torch.ones_like(ctx), max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
            txt = tok.decode(g[0, first:], skip_special_tokens=True).lstrip()
            out[i][lab] = txt.split("\n")[0][:80]
    del model; torch.cuda.empty_cache()
json.dump(out, open(os.path.expandvars("/scratch/$USER") + "/cs239/tmp/real_examples.json", "w"), indent=1)
print("ok")
