"""Decay vs overwrite on RepoBench cross-file-only (same 344 targets as rb_xfile.py). Span = from the end of the last
"# Path:" snippet naming the target to the gold line prefix. Conditions: natural; decay_only (linear states after the span
= states before it x the decay its gates applied; GLA/GDN only); span_removed (prompt = text up to the end of that
snippet + newline + gold line prefix, i.e. the counterpart of CrossCodeEval's t0). Prefix / full metrics.
Usage: python rb_decay.py --model m-a-p/1.3B-100B-GLA-pure --tag gla"""
import argparse
import json
import re

import torch
import torch.nn.functional as F

import os
if not os.environ.get("NO_FLA"):
    import fla  # noqa: F401
from bench_eval import load_model, repobench_items, word_re
from eval_controlled import continues_identifier
from mask_hybrid import _clone
from raw_mech import score

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_len", type=int, default=2048)
    args = ap.parse_args()
    tok, model = load_model(args.model)
    layers = model.model.layers
    a0 = getattr(layers[0], "attn", None)
    gla = hasattr(a0, "gk_proj"); gdn = hasattr(a0, "A_log")
    ctl = {"on": False, "ls": {}}

    def hook(i):
        a = layers[i].attn

        def f(mod, inp, out):
            if ctl["on"]:
                g = (F.logsigmoid(out.float()) / a.gate_logit_normalizer) if gla else \
                    (-a.A_log.float().exp() * F.softplus(out.float() + a.dt_bias.float()))
                ctl["ls"][i] = g[0].sum(0)
        return f
    if gla or gdn:
        for i in range(len(layers)):
            (layers[i].attn.gk_proj if gla else layers[i].attn.a_proj).register_forward_hook(hook(i))
    fout = open(f"{OUT}/{args.tag}_rbdecay{'' if args.max_len == 2048 else args.max_len}.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in repobench_items(tok, "ctx", args.max_len, ["2k", "4k"]):
            cf, inf, gt = it["text"][:it["ctx_len"]], it["text"][it["ctx_len"]:], it["gt"]
            tgt = None
            for m in re.finditer(r"[A-Za-z_]\w*", gt):
                w = m.group(0)
                if word_re(w).search(cf) and not word_re(w).search(inf + gt[:m.start()]) and \
                        len(tok(w, add_special_tokens=False).input_ids) >= 2:
                    tgt = (w, m.start()); break
            if tgt is None:
                continue
            w, s = tgt
            wr = word_re(w)
            text = cf + inf + gt[:s]
            enc = tok(text + w, return_offsets_mapping=True)
            offs = enc.offset_mapping
            span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
            if len(span) < 2 or offs[span[-1]][1] != len(text) + len(w):
                continue
            first = span[0]
            starts = [mm.start() for mm in re.finditer(r"# Path: ", cf)] + [len(cf)]
            m_end = None
            for a, b in zip(starts[:-1], starts[1:]):
                if wr.search(cf[a:b]):
                    m_end = b
            if m_end is None:
                continue
            c1 = next(j for j, (a, b) in enumerate(offs) if a >= m_end and j > 0)
            c2 = min(next((j for j, (a, b) in enumerate(offs) if a >= len(cf + inf) and j > 0), first), first - 1)
            if not c1 < c2:
                continue
            ids = torch.tensor([enc.input_ids], device="cuda")
            gold = enc.input_ids[first:]

            def fin(pred):
                match = [p == g for p, g in zip(pred[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                return {"prefix": int(all(match[1:]) and ended), "full": int(all(match) and ended)}
            row = {"id": it["id"], "span_tokens": c2 - c1}
            row["natural"] = fin(model(ids).logits[0, first - 1:].argmax(-1).tolist())
            r0 = score(model, tok, cf[:m_end] + ("" if cf[:m_end].endswith("\n") else "\n") + gt[:s], w)
            if r0 is None:
                continue
            row["span_removed"] = {k: int(v) for k, v in r0.items()}
            if gla or gdn:
                pkv = model(ids[:, :c1], use_cache=True).past_key_values
                lin = list(range(len(layers)))
                s1 = {i: _clone(pkv.layers[i].state["recurrent_state"]) for i in lin}
                ctl["on"] = True; ctl["ls"] = {}
                model(ids[:, c1:c2], past_key_values=pkv, use_cache=True)
                ctl["on"] = False
                for i in lin:
                    S = s1[i]; ls = ctl["ls"][i]
                    D = ls.view(S.shape[1], S.shape[3]).exp()[None, :, None, :] if gla else ls.exp()[None, :, None, None]
                    pkv.layers[i].state["recurrent_state"] = (S.float() * D).to(S.dtype)
                row["decay_only"] = fin(model(ids[:, c2:], past_key_values=pkv, use_cache=True).logits[0, first - 1 - c2:].argmax(-1).tolist())
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
    print(f"[{args.tag} rbdecay] done {n}", flush=True)


if __name__ == "__main__":
    main()
