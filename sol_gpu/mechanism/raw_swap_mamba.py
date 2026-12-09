"""Single-layer state restore for Mamba-2 8B on CrossCodeEval cross-file-only examples it gets wrong (natural run, from
raw_decay_mamba.py output). Same idea as raw_swap.py: put layer k's SSM state back to its value right before the span
(real donor) or to the state from the same prefix with the name replaced by a dummy (control), keep everything else
natural, decode the call line + name token by token. Configs: each single layer, blocks of 8, all.
Usage: NO_FLA=1 python raw_swap_mamba.py --model ib-ssm/mamba2-8b-3t-4k-hf --tag nv_mamba2"""
import os
import argparse
import copy
import json

import torch

from bench_eval import load_model, word_re
from xfile_items import xfile_items
from eval_controlled import continues_identifier

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bench", choices=["cceval", "repobench"], default="cceval")
    ap.add_argument("--max_len", type=int, default=2048)
    args = ap.parse_args()
    tok, model = load_model(args.model)
    nl = len(model.backbone.layers)
    wrong = {json.loads(l)["id"] for l in open(f"{OUT}/{args.tag}_rawdecay{'' if args.bench == 'cceval' else '_rb'}.jsonl") if not json.loads(l)["natural"]["prefix"]}
    fout = open(f"{OUT}/{args.tag}_swap{'' if args.bench == 'cceval' else '_rb'}.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in xfile_items(tok, args.bench, args.max_len):
            if it["id"] not in wrong:
                continue
            text, name, m_end, line_start = it["text"], it["name"], it["m_end"], it["line_start"]
            w = word_re(name)
            enc = tok(text + name, return_offsets_mapping=True)
            offs = enc.offset_mapping
            first = [j for j, (a, b) in enumerate(offs) if b > len(text)][0]
            c1 = next(j for j, (a, b) in enumerate(offs) if a >= m_end and j > 0)
            c2 = min(next((j for j, (a, b) in enumerate(offs) if a >= line_start and j > 0), first), first - 1)
            ids = torch.tensor([enc.input_ids], device="cuda")
            gold = enc.input_ids[first:]
            pre = model(ids[:, :c1], use_cache=True).cache_params
            s_pre = [pre.ssm_states[k].clone() for k in range(nl)]; del pre
            dummy = "zq" + name[::-1].lower().strip("_")
            cid = tok(w.sub(dummy, text[:m_end]), return_tensors="pt").input_ids.cuda()
            pc = model(cid, use_cache=True).cache_params
            s_ctl = [pc.ssm_states[k].clone() for k in range(nl)]; del pc
            nat = model(ids[:, :c2], use_cache=True).cache_params
            configs = {"none": []}
            for k in range(nl):
                configs[f"L{k}"] = [k]
            for b in range(0, nl, 8):
                configs[f"B{b}-{min(b + 7, nl - 1)}"] = list(range(b, min(b + 8, nl)))
            configs["all"] = list(range(nl))
            row = {"id": it["id"]}
            for cname, layers in configs.items():
                for src, suf in ((s_pre, ""), (s_ctl, "_ctrl")):
                    if cname == "none" and suf:
                        continue
                    cache = copy.deepcopy(nat)
                    for k in layers:
                        cache.ssm_states[k] = src[k].clone()
                    preds = []
                    for pos in range(c2, ids.shape[1]):
                        o = model(ids[:, pos:pos + 1], cache_params=cache, use_cache=True,
                                  cache_position=torch.tensor([pos], device="cuda"))
                        cache = o.cache_params
                        if pos >= first - 1:
                            preds.append(int(o.logits[0, -1].argmax()))
                    match = [p == g for p, g in zip(preds[: len(gold)], gold)]
                    ended = not continues_identifier(tok.convert_ids_to_tokens(preds[len(gold)]))
                    row[cname + suf] = int(all(match[1:]) and ended)
                    del cache
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
            print(f"[{args.tag} swap] {n}/{len(wrong)}", flush=True)
    print(f"[{args.tag} swap] done {n}", flush=True)


if __name__ == "__main__":
    main()
