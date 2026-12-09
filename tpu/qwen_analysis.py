"""Qwen3.5 Base (GDN : gated attention 3 : 1 hybrid), analysis only, CPU, HF transformers reference implementation
(separate venv ~/.venvs/qwen, transformers >= 5; eager attention). CCEval Python cross-file-only items (name only in
the cross-file block), official prompt, teacher-forced:
  prefix   : given the name's first token, the rest of the name is the greedy continuation (as in tf_eval)
  first    : the name's first token is the greedy prediction at the call position
Arms per item: plain; no-context (in-file part only); each full-attention layer blocked from the cross-file block
(queries after the block may not attend to block keys in that layer); all attention layers blocked; repeat_filt
placement (the filtered block-identifier list before the call line, tf_eval.place). Gold-free attention-layer ranking:
attention mass of the last prompt token on the block, mean over heads, per attention layer. Key geometry of the GDN
layers (keys after the short conv, before normalization): mean pairwise cosine and effective rank per head, on the
first 48 prompts.
  ~/.venvs/qwen/bin/python tpu/qwen_analysis.py --model Qwen/Qwen3.5-0.8B-Base --tag qwen35_08b --shard 0 --nshard 4
      -> $RESULTS/qwen/{tag}.part{shard}.json, {tag}_keygeom.pt (shard 0)
"""
import argparse
import ast
import hashlib
import json
import keyword
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NO_FLA", "1")
sys.path[:0] = [os.path.join(HERE, "..", "lib")]
import bench_eval  # noqa: E402
from bench_eval import word_re  # noqa: E402

R = os.environ.get("RESULTS", os.path.join(HERE, "..", "results_tpu"))
# tf_eval.place / _filtered_names without importing tf_eval (it needs fla): compile just those functions
_src = open(os.path.join(HERE, "tf_eval.py")).read()
_ns = {"re": re, "_KW": set(keyword.kwlist)}
for node in ast.parse(_src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("place", "_filtered_names"):
        exec(compile(ast.Module([node], []), "tf_eval.py", "exec"), _ns)
place = _ns["place"]

STATE = {"block": None, "cb": None, "cap": None, "kcap": None}


def patch(model):
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    orig_attn = M.Qwen3_5Attention.forward

    def attn_fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
        cb = STATE["cb"]
        if attention_mask is not None and cb and (STATE["block"] == "all" or STATE["block"] == self.layer_idx):
            attention_mask = attention_mask.clone()
            attention_mask[:, :, cb:, :cb] = torch.finfo(attention_mask.dtype).min
        out, w = orig_attn(self, hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
        if STATE["cap"] is not None and w is not None and cb:
            STATE["cap"][self.layer_idx] = float(w[0, :, -1, :cb].sum(-1).mean())
        return out, w
    M.Qwen3_5Attention.forward = attn_fwd
    orig_split = torch.split
    orig_gdn = M.Qwen3_5GatedDeltaNet.forward

    def gdn_fwd(self, hidden_states, *a, **kw):
        if STATE["kcap"] is None:
            return orig_gdn(self, hidden_states, *a, **kw)
        li = self.layer_idx

        def split(t, sizes, dim=0):
            out = orig_split(t, sizes, dim)
            if isinstance(sizes, (list, tuple)) and len(sizes) == 3 and sizes[0] == self.key_dim:
                k = out[1][0].reshape(out[1].shape[1], -1, self.head_k_dim).double()       # [T, H, K]
                d = STATE["kcap"].setdefault(li, {"n": 0, "su": 0, "sk": 0, "skk": 0})
                u = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                d["n"] += k.shape[0]; d["su"] = d["su"] + u.sum(0); d["sk"] = d["sk"] + k.sum(0)
                d["skk"] = d["skk"] + torch.einsum("thi,thj->hij", k, k)
            return out
        torch.split = split
        try:
            return orig_gdn(self, hidden_states, *a, **kw)
        finally:
            torch.split = orig_split
    M.Qwen3_5GatedDeltaNet.forward = gdn_fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    bench_eval.CCEVAL = os.path.expanduser("~/data/cceval/extracted/python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").eval()
    patch(model)
    lt = model.config.layer_types if hasattr(model.config, "layer_types") else model.config.text_config.layer_types
    attn_layers = [i for i, t in enumerate(lt) if t == "full_attention"]
    os.makedirs(os.path.join(R, "qwen"), exist_ok=True)
    out_p = os.path.join(R, "qwen", f"{a.tag}.part{a.shard}.json")
    rows = [json.loads(l) for l in open(out_p)] if os.path.exists(out_p) else []
    done = {r["id"] for r in rows}
    f = open(out_p, "a")

    def score(text, name):
        enc = tok(text + name, return_offsets_mapping=True)
        span = [j for j, (x, y) in enumerate(enc.offset_mapping) if y > len(text)]
        if len(span) < 1 or enc.offset_mapping[span[-1]][1] != len(text) + len(name):
            return None
        ids = torch.tensor([enc.input_ids])
        with torch.no_grad():
            lg = model(ids).logits[0]
        pred = lg.argmax(-1)
        first = bool(pred[span[0] - 1] == ids[0, span[0]])
        prefix = all(bool(pred[j - 1] == ids[0, j]) for j in span[1:]) if len(span) > 1 else first
        return {"first": first, "prefix": prefix}

    k = -1
    if a.shard == 0:
        STATE["kcap"] = {}
    for it in bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25"):
        cl, name, text = it["ctx_len"], it["name"], it["text"]
        if not cl or not name or not word_re(name).search(text[:cl]) or word_re(name).search(text[cl:]):
            continue          # xfile items only
        k += 1
        if k % a.nshard != a.shard or it["id"] in done:
            continue
        if a.limit and k >= a.limit:
            break
        enc = tok(text, return_offsets_mapping=True)
        cb = next((j for j, (x, y) in enumerate(enc.offset_mapping) if x >= cl and j > 0), None)
        rec = {"id": it["id"]}
        STATE.update(block=None, cb=cb, cap={})
        rec["plain"] = score(text, name)
        rec["share"] = dict(STATE["cap"])
        STATE["cap"] = None
        if STATE["kcap"] is not None and len(rows) >= 48:
            torch.save(STATE["kcap"], os.path.join(R, "qwen", f"{a.tag}_keygeom_raw.pt")); STATE["kcap"] = None
        for l in attn_layers + ["all"]:
            STATE.update(block=l)
            rec[f"block_{l}"] = score(text, name)
        STATE.update(block=None, cb=None)
        rec["noctx"] = score(text[cl:], name)
        rt = place(it, "repeat_filt", tok, 2048)[0]
        rec["repeat_filt"] = score(rt, name)
        rows.append(rec)
        f.write(json.dumps(rec) + "\n"); f.flush()
    if STATE["kcap"]:
        torch.save(STATE["kcap"], os.path.join(R, "qwen", f"{a.tag}_keygeom_raw.pt"))
    print("done", a.tag, a.shard, len(rows))


if __name__ == "__main__":
    main()
