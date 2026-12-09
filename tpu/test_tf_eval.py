"""Padding / TPU check for tf_eval.py: score the first N items unpadded on CPU (fp32) and compare with a TPU jsonl
written by tf_eval.py (run it first with the same --model/--setting/--subset/--limit, ideally --dtype fp32
--precision highest so that only padding and the device differ).

  python tpu/test_tf_eval.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --setting ctx --subset xfile --limit 16 \
      --tpu_jsonl results_tpu/bench/gdn_pad_cceval_ctx.jsonl
"""
import argparse
import json
import types

import torch

import tf_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--setting", default="ctx")
    ap.add_argument("--subset", default="xfile")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--tpu_jsonl", required=True)
    a = ap.parse_args()
    args = types.SimpleNamespace(bench="cceval", setting=a.setting, subset=a.subset, max_len=2048, retrieval="rg1_bm25",
                                 levels="2k,4k", limit=a.limit, gen=False)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    torch.set_num_threads(64)
    tpu = {r["id"]: r for r in map(json.loads, open(a.tpu_jsonl))}
    worst, same = 0.0, 0
    items = tf_eval.build_items(tok, args)
    for row, job, _ in items:
        if job is None:
            continue
        with torch.no_grad():
            logits = model(torch.tensor([job["ids"]]), use_cache=False).logits[0].float()
        lp = torch.log_softmax(logits, -1)
        ids = job["ids"]
        lp_next = [lp[t, ids[t + 1]].item() for t in range(len(ids) - 1)] + [0.0]
        r = tf_eval.finish_row(dict(row), job, logits.argmax(-1).tolist(), lp_next, tok)
        t = tpu[r["id"]]
        d = abs(r["logprob"] - t["logprob"])
        worst = max(worst, d)
        same += (r["prefix"], r["full"]) == (t["prefix"], t["full"])
        print(f"{r['id']:28s} n={r['n_tokens']:5d} prefix cpu/tpu {r['prefix']}/{t['prefix']} "
              f"full {r['full']}/{t['full']} logprob {r['logprob']:.4f}/{t['logprob']:.4f}")
    n = sum(j is not None for _, j, _ in items)
    print(f"same prefix+full on {same}/{n}; max |logprob diff| {worst:.2e}")


if __name__ == "__main__":
    main()
