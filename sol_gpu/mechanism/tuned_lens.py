"""Tuned lens + gate values on unmodified CrossCodeEval (name only in the cross-file context).
1. Fit, per layer l, an affine map h_l -> h_L (ridge) on in-file code from CrossCodeEval examples outside the 363
   (generic next-token data, nothing about names), so each layer's hidden state can be read through the final norm + head.
2. On the 363 examples, read the rest of the name (tokens 2..n, teacher-forced, summed log-prob) at every layer,
   for the real prompt (t100) and for the call line placed right after the context chunk naming the target (t0).
3. Gate values: per layer, the total log forget factor applied over the span between that chunk and the call line
   (GLA: mean over key dims of sum log-sigmoid(gk)/normalizer; GDN: mean over heads of sum g). DeltaNet has no gate.
Usage: python tuned_lens.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn"""
import os
import argparse
import json
import random

import torch
import torch.nn.functional as F

import fla  # noqa: F401
from bench_eval import cceval_items, load_model, word_re

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n_fit", type=int, default=200)
    args = ap.parse_args()
    tok, model = load_model(args.model)
    layers = model.model.layers
    nl = len(layers)
    gla = hasattr(layers[0].attn, "gk_proj"); gdn = hasattr(layers[0].attn, "A_log")
    items = list(cceval_items(tok, "ctx", 2048, "rg1_bm25"))
    target = []
    for it in items:
        w = word_re(it["name"]); cl = it["ctx_len"]
        if w.search(it["text"][:cl]) and not w.search(it["text"][cl:]):
            target.append(it)
    tids = {it["id"] for it in target}
    rng = random.Random(0)
    fit_items = [it for it in items if it["id"] not in tids]
    rng.shuffle(fit_items)
    # 1. collect (h_l, h_L) pairs
    X = [[] for _ in range(nl)]; Y = []
    with torch.inference_mode():
        for it in fit_items[: args.n_fit]:
            ids = tok(it["text"][it["ctx_len"]:], return_tensors="pt").input_ids[:, -1024:].cuda()
            hs = model(ids, output_hidden_states=True).hidden_states  # nl+1 (embeddings + each layer output)
            pos = torch.tensor(sorted(rng.sample(range(16, ids.shape[1]), min(48, ids.shape[1] - 16))), device="cuda")
            for l in range(nl):
                X[l].append(hs[l + 1][0, pos].float())
            Y.append(hs[nl][0, pos].float())
    Y = torch.cat(Y)
    maps = []
    for l in range(nl):
        Xl = torch.cat(X[l]); Xb = torch.cat([Xl, torch.ones(len(Xl), 1, device="cuda")], 1)
        A = Xb.T @ Xb + 1e-2 * len(Xl) * torch.eye(Xb.shape[1], device="cuda")
        maps.append(torch.linalg.solve(A, Xb.T @ Y))
    del X

    def read(hs, ps, golds):  # summed log-prob of the rest of the name (tokens 2..n, teacher-forced) at each layer
        out = []
        ps = torch.tensor(ps, device="cuda"); g = torch.tensor(golds, device="cuda")
        for l in range(nl):
            h = hs[l + 1][0, ps].float()
            h = torch.cat([h, torch.ones(len(ps), 1, device="cuda")], 1) @ maps[l]
            lp = torch.log_softmax(model.lm_head(model.model.norm(h.to(hs[0].dtype))).float(), -1)
            out.append(float(lp[torch.arange(len(ps)), g].sum()))
        return out
    ctl = {"on": False, "g": {}}

    def hook(i):
        a = layers[i].attn

        def f(mod, inp, out):
            if ctl["on"]:
                g = (F.logsigmoid(out.float()) / a.gate_logit_normalizer) if gla else \
                    (-a.A_log.float().exp() * F.softplus(out.float() + a.dt_bias.float()))
                ctl["g"][i] = g[0]  # [T, H*K] or [T, H]
        return f
    if gla or gdn:
        for i in range(nl):
            (layers[i].attn.gk_proj if gla else layers[i].attn.a_proj).register_forward_hook(hook(i))
    fout = open(f"{OUT}/{args.tag}_lens.jsonl", "w")
    with torch.inference_mode():
        for it in target:
            text, name = it["text"], it["name"]
            w = word_re(name)
            ends = [b for a, b in it["chunks"] if w.search(text[a:b])]
            if not ends:
                continue
            m_end = ends[-1]; line_start = text.rfind("\n") + 1
            row = {"id": it["id"]}
            for cond, t in (("t100", text), ("t0", text[:m_end] + ("" if text[:m_end].endswith("\n") else "\n") + text[line_start:])):
                enc = tok(t + name, return_offsets_mapping=True)
                span = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > len(t)]
                if len(span) < 2:
                    break
                ids = torch.tensor([enc.input_ids], device="cuda")
                ctl["on"] = cond == "t100"; ctl["g"] = {}
                hs = model(ids, output_hidden_states=True).hidden_states
                ctl["on"] = False
                row[cond] = read(hs, span[:-1], enc.input_ids[span[1]:span[-1] + 1])
                if cond == "t100" and ctl["g"]:
                    c1 = next(j for j, (a, b) in enumerate(enc.offset_mapping) if a >= m_end and j > 0)
                    c2 = next(j for j, (a, b) in enumerate(enc.offset_mapping) if a >= line_start and j > 0)
                    row["gate_sum"] = [float(ctl["g"][i][c1:c2].sum(0).mean()) for i in range(nl)]
                    row["span"] = c2 - c1
            if "t0" in row:
                fout.write(json.dumps(row) + "\n"); fout.flush()
    print(f"[{args.tag} lens] done", flush=True)


if __name__ == "__main__":
    main()
