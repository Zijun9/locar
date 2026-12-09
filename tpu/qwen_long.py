"""Qwen3.5 at long range (experiments/v3m_extensions.md, item 4). CPU, HF reference implementation (sdpa attention).
CCEval xfile items (Qwen tokenizer), the first 150 by md5 of the id. The distance between the cross-file block and
the call is raised by inserting unrelated code between the block and the in-file part: cross-file blocks of other
repositories (taken in md5 order, as fix_eval --swap_block uses blocks of other repositories), until the prompt
reaches the target length (2k = nothing inserted, 8k, 16k tokens). Arms per length, teacher-forced first token and
prefix of the name:
  plain        the prompt as built
  repeat_filt  the filtered identifier list of the original block as a comment line before the call (tf_eval.place)
  block_all    every attention layer blocked from the original block (queries after it may not attend to it)
  ~/.venvs/qwen/bin/python tpu/qwen_long.py --model Qwen/Qwen3.5-0.8B-Base --tag qwen35_08b --shard 0 --nshard 4
      -> $RESULTS/qwen/{tag}_long.part{shard}.json
"""
import argparse
import hashlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NO_FLA", "1")
sys.path[:0] = [os.path.join(HERE, "..", "lib"), HERE]
import bench_eval  # noqa: E402
from bench_eval import word_re  # noqa: E402
from qwen_analysis import place  # noqa: E402

R = os.environ.get("RESULTS", os.path.join(HERE, "..", "results_tpu"))
STATE = {"cb": None}


def patch():
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    orig = M.Qwen3_5Attention.forward

    def fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
        cb = STATE["cb"]
        if cb:
            T = hidden_states.shape[1]
            allow = torch.ones(T, T, dtype=torch.bool).tril()
            allow[cb:, :cb] = False
            attention_mask = torch.zeros(1, 1, T, T, dtype=hidden_states.dtype).masked_fill(~allow, torch.finfo(hidden_states.dtype).min)
        return orig(self, hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
    M.Qwen3_5Attention.forward = fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--lengths", default="2048,8192,16384")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    bench_eval.CCEVAL = os.path.expanduser("~/data/cceval/extracted/python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").eval()
    patch()
    repo = {}
    for l in open(f"{bench_eval.CCEVAL}/line_completion_rg1_bm25.jsonl"):
        r = json.loads(l); repo[r["metadata"]["task_id"]] = r["metadata"]["repository"]
    items = list(bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25"))
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
    filler_pool = sorted([(md5(it["id"]), it["id"], it["text"][:it["ctx_len"]]) for it in items if it["ctx_len"]])
    xf = [it for it in items if it["ctx_len"] and it["name"] and word_re(it["name"]).search(it["text"][:it["ctx_len"]])
          and not word_re(it["name"]).search(it["text"][it["ctx_len"]:])]
    xf = sorted(xf, key=lambda it: md5(it["id"]))[: a.n]
    out_p = os.path.join(R, "qwen", f"{a.tag}_long.part{a.shard}.json")
    done = {json.loads(l)["id"] for l in open(out_p)} if os.path.exists(out_p) else set()
    f = open(out_p, "a")

    def score(text, name, cb=None):
        enc = tok(text + name, return_offsets_mapping=True)
        span = [j for j, (x, y) in enumerate(enc.offset_mapping) if y > len(text)]
        if not span or enc.offset_mapping[span[-1]][1] != len(text) + len(name):
            return None
        ids = torch.tensor([enc.input_ids])
        STATE["cb"] = cb
        with torch.no_grad():
            pred = model(ids).logits[0].argmax(-1)
        STATE["cb"] = None
        first = bool(pred[span[0] - 1] == ids[0, span[0]])
        prefix = all(bool(pred[j - 1] == ids[0, j]) for j in span[1:]) if len(span) > 1 else first
        return {"first": first, "prefix": prefix, "ntok": len(enc.input_ids)}

    for k, it in enumerate(xf):
        if k % a.nshard != a.shard or it["id"] in done:
            continue
        cl, name, text = it["ctx_len"], it["name"], it["text"]
        block, rest = text[:cl], text[cl:]
        rt = place(it, "repeat_filt", tok, 2048)[0]
        rest_rep = rt[cl:]
        cb = len(tok(block).input_ids)
        rec = {"id": it["id"]}
        for L in [int(x) for x in a.lengths.split(",")]:
            fill, n = "", len(tok(text).input_ids)
            for _, j, blk in filler_pool:
                if n >= L - 64:
                    break
                if repo.get(j) == repo.get(it["id"]) or word_re(name).search(blk):
                    continue
                add = blk
                fill += add; n += len(tok(add).input_ids)
            rec[str(L)] = {"inserted_tokens": n - len(tok(text).input_ids),
                           "plain": score(block + fill + rest, name),
                           "repeat_filt": score(block + fill + rest_rep, name),
                           "block_all": score(block + fill + rest, name, cb=cb)}
        f.write(json.dumps(rec) + "\n"); f.flush()
    print("done", a.tag, a.shard)


if __name__ == "__main__":
    main()
