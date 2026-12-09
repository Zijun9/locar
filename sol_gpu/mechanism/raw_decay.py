"""Decay vs overwrite on unmodified CrossCodeEval (name only in the cross-file context), the insertion test's
counterfactual applied to the real text between the context chunk naming the target and the call line.
Segments: [prefix up to the end of that chunk] -> [span: rest of the context + in-file code] -> [call line + name].
  natural    : as is
  decay_only : linear states after the span = state before the span x the decay the gates applied over the span
               (keep the forgetting, drop everything the span wrote)
  no_decay   : gates forced open during the span (no forgetting), the span still writes
Prefix / full metric as elsewhere. Usage: python raw_decay.py --model m-a-p/1.3B-100B-GLA-pure --tag gla"""
import os
import argparse
import json

import torch
import torch.nn.functional as F

import fla  # noqa: F401
from bench_eval import cceval_items, load_model, word_re
from eval_controlled import continues_identifier
from mask_hybrid import _clone

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    tok, model = load_model(args.model)
    layers = model.model.layers
    gla = hasattr(layers[0].attn, "gk_proj")
    has_gate = gla or hasattr(layers[0].attn, "A_log")
    if not has_gate:
        raise SystemExit("no forget gate (plain DeltaNet): decay_only / no_decay undefined")
    lin = list(range(len(layers)))
    ctl = {"mode": None, "logsum": {}}

    def hook(i):
        a = layers[i].attn

        def f(mod, inp, out):
            if ctl["mode"] == "open":
                return torch.full_like(out, 30.0 if gla else -30.0)
            if ctl["mode"] == "record":
                g = (F.logsigmoid(out.float()) / a.gate_logit_normalizer) if gla else \
                    (-a.A_log.float().exp() * F.softplus(out.float() + a.dt_bias.float()))
                ctl["logsum"][i] = g[0].sum(0)
            return None
        return f
    for i in lin:
        (layers[i].attn.gk_proj if gla else layers[i].attn.a_proj).register_forward_hook(hook(i))
    fout = open(f"{OUT}/{args.tag}_rawdecay.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
            text, name, cl = it["text"], it["name"], it["ctx_len"]
            w = word_re(name)
            if not w.search(text[:cl]) or w.search(text[cl:]):
                continue
            ends = [b for a, b in it["chunks"] if w.search(text[a:b])]
            if not ends:
                continue
            m_end, line_start = ends[-1], text.rfind("\n") + 1
            enc = tok(text + name, return_offsets_mapping=True)
            offs = enc.offset_mapping
            span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
            if len(span) < 2 or offs[span[-1]][1] != len(text) + len(name):
                continue
            first = span[0]
            c1 = next(j for j, (a, b) in enumerate(offs) if a >= m_end and j > 0)
            c2 = next(j for j, (a, b) in enumerate(offs) if a >= line_start and j > 0)
            if not c1 < c2 < first:
                continue
            ids = torch.tensor([enc.input_ids], device="cuda")
            gold = enc.input_ids[first:]
            row = {"id": it["id"], "span_tokens": c2 - c1}
            for var in ("natural", "decay_only", "no_decay"):
                pkv = model(ids[:, :c1], use_cache=True).past_key_values
                s1 = {i: _clone(pkv.layers[i].state["recurrent_state"]) for i in lin}
                ctl["mode"] = "open" if var == "no_decay" else ("record" if var == "decay_only" else None)
                model(ids[:, c1:c2], past_key_values=pkv, use_cache=True)
                ctl["mode"] = None
                if var == "decay_only":
                    for i in lin:
                        S = s1[i]; ls = ctl["logsum"][i]
                        D = ls.view(S.shape[1], S.shape[3]).exp()[None, :, None, :] if gla else ls.exp()[None, :, None, None]
                        pkv.layers[i].state["recurrent_state"] = (S.float() * D).to(S.dtype)
                pred = model(ids[:, c2:], past_key_values=pkv, use_cache=True).logits[0, first - 1 - c2:].argmax(-1).tolist()
                match = [a == b for a, b in zip(pred[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                row[var] = {"prefix": int(all(match[1:]) and ended), "full": int(all(match) and ended)}
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
    print(f"[{args.tag} rawdecay] done {n}", flush=True)


if __name__ == "__main__":
    main()
