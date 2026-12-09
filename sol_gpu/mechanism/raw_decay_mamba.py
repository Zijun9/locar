"""Decay-only counterfactual for Mamba-2 8B on unmodified CrossCodeEval (name only in the cross-file context), same span
as raw_decay.py. In Mamba-2 the step size dt scales both the decay and the write, so 'no_decay' is not separable; only
decay_only is run: SSM states after the span = states before the span x exp(A * sum of dt over the span) (drop what the
span wrote, keep its forgetting). Conv states come from the natural run. The call line + name are then decoded
token by token from the cache (teacher-forced), for natural and decay_only; prefix / full metrics.
Usage: NO_FLA=1 python raw_decay_mamba.py --model ib-ssm/mamba2-8b-3t-4k-hf --tag nv_mamba2"""
import os
import argparse
import copy
import json

import torch
import torch.nn.functional as F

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
    mix = [l.mixer for l in model.backbone.layers]
    rec = {"on": False, "dt": {}}

    def hook(k):
        m = mix[k]

        def f(mod, inp, out):
            if rec["on"]:
                dt = out[0, :, -m.num_heads:].float()
                dt = F.softplus(dt + m.dt_bias.float())
                if m.time_step_limit != (0.0, float("inf")):
                    dt = dt.clamp(*m.time_step_limit)
                rec["dt"][k] = dt
        return f
    for k, m in enumerate(mix):
        m.in_proj.register_forward_hook(hook(k))
    fout = open(f"{OUT}/{args.tag}_rawdecay{'' if args.bench == 'cceval' else '_rb'}.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in xfile_items(tok, args.bench, args.max_len):
            text, name, m_end, line_start = it["text"], it["name"], it["m_end"], it["line_start"]
            enc = tok(text + name, return_offsets_mapping=True)
            offs = enc.offset_mapping
            span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
            if len(span) < 2 or offs[span[-1]][1] != len(text) + len(name):
                continue
            first = span[0]
            c1 = next(j for j, (a, b) in enumerate(offs) if a >= m_end and j > 0)
            c2 = min(next((j for j, (a, b) in enumerate(offs) if a >= line_start and j > 0), first), first - 1)
            if not c1 < c2 < first:
                continue
            ids = torch.tensor([enc.input_ids], device="cuda")
            gold = enc.input_ids[first:]
            pre = model(ids[:, :c1], use_cache=True).cache_params
            s_pre = [pre.ssm_states[k].clone() for k in range(len(mix))]
            del pre
            rec["on"] = True; rec["dt"] = {}
            nat = model(ids[:, :c2], use_cache=True).cache_params
            rec["on"] = False
            row = {"id": it["id"], "span_tokens": c2 - c1}
            for var in ("natural", "decay_only"):
                cache = copy.deepcopy(nat) if var == "decay_only" else nat
                if var == "decay_only":
                    for k, m in enumerate(mix):
                        dsum = rec["dt"][k][c1:c2].sum(0)  # [H]
                        D = torch.exp(-torch.exp(m.A_log.float()) * dsum)  # [H]
                        S = s_pre[k]
                        cache.ssm_states[k] = (S.float() * D[None, :, None, None]).to(S.dtype)
                preds = []
                for pos in range(c2, ids.shape[1]):
                    o = model(ids[:, pos:pos + 1], cache_params=cache, use_cache=True,
                              cache_position=torch.tensor([pos], device="cuda"))
                    cache = o.cache_params
                    if pos >= first - 1:
                        preds.append(int(o.logits[0, -1].argmax()))
                match = [p == g for p, g in zip(preds[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(preds[len(gold)]))
                row[var] = {"prefix": int(all(match[1:]) and ended), "full": int(all(match) and ended)}
                if var == "natural":
                    nat = None
                    rec["on"] = False
                    nat_again = model(ids[:, :c2], use_cache=True).cache_params
                    nat = nat_again
            # reference: call line placed right after the naming chunk (t0), single pass
            t0 = text[:m_end] + ("" if text[:m_end].endswith("\n") else "\n") + text[line_start:]
            e0 = tok(t0 + name, return_offsets_mapping=True)
            sp0 = [j for j, (a, b) in enumerate(e0.offset_mapping) if b > len(t0)]
            if len(sp0) >= 2:
                pr = model(torch.tensor([e0.input_ids], device="cuda")).logits[0, sp0[0] - 1:].argmax(-1).tolist()
                g0 = e0.input_ids[sp0[0]:]
                mt = [p == g for p, g in zip(pr[: len(g0)], g0)]
                en = not continues_identifier(tok.convert_ids_to_tokens(pr[len(g0)]))
                row["t0"] = {"prefix": int(all(mt[1:]) and en), "full": int(all(mt) and en)}
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
            if n % 50 == 0:
                print(f"[{args.tag} rawdecay] {n}", flush=True)
    print(f"[{args.tag} rawdecay] done {n}", flush=True)


if __name__ == "__main__":
    main()
