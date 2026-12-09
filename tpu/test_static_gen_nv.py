"""NVIDIA 8B: static generation (padded prefill + static states / StaticCache) vs greedy decoding by full recomputation
(the whole sequence re-run every step, no cache), CPU fp32, a few short CrossCodeEval prompts. Tokens must match.

  PJRT_DEVICE=CPU python tpu/test_static_gen_nv.py --tags nv_mamba2,nv_hybrid,nv_transformer --n 2
"""
import argparse
import sys

import torch

import bench_eval
import nv_models
import static_gen
import tf_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="nv_mamba2,nv_hybrid,nv_transformer")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=400)
    a = ap.parse_args()
    torch.set_num_threads(96)
    tf_eval.env_paths("python")
    bad = 0
    for tag in a.tags.split(","):
        tok, model, fam = nv_models.load(tag, torch.float32, "cpu")
        stop = bench_eval.stop_fn_factory(tok, "cceval")
        for i, it in enumerate(bench_eval.cceval_items(tok, "ctx", a.max_len, "rg1_bm25")):
            if i >= a.n:
                break
            ids = tok(it["text"]).input_ids
            ref, cur = [], list(ids)
            with torch.no_grad():
                for _ in range(20):
                    t = int(model(torch.tensor([cur]), use_cache=False).logits[0, -1].argmax())
                    ref.append(t); cur.append(t)
                    if t == tok.eos_token_id or stop(ref):
                        break
            out = static_gen.generate(model, ids, stop, 20, bucket=-(-len(ids) // 128) * 128 + 64,
                                      eos_id=tok.eos_token_id, family=fam)
            ok = out == ref
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {tag} #{i} n={len(ids)} {tok.decode(out)[:50]!r}"
                  + ("" if ok else f" | ref {tok.decode(ref)[:50]!r}"), flush=True)
        del model
    print("mismatches:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
