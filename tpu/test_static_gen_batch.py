"""generate_batch == generate per prompt (CPU fp32), prompts of different lengths in one bucket.
  PJRT_DEVICE=CPU python tpu/test_static_gen_batch.py --models transformer,gdn_h3,gdn
"""
import argparse
import sys

import torch

import bench_eval
import static_gen
import tf_eval
from test_static_gen import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="transformer,gdn_h3,gdn")
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(48)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    bad = 0
    for tag in a.models.split(","):
        tok = AutoTokenizer.from_pretrained(MODELS.get(tag, tag))
        model = AutoModelForCausalLM.from_pretrained(MODELS.get(tag, tag), torch_dtype=torch.float32).eval()
        stop = bench_eval.stop_fn_factory(tok, "cceval")
        ids = [tok(it["text"]).input_ids for _, it in zip(range(a.n), bench_eval.cceval_items(tok, "ctx", 1024, "rg1_bm25"))]
        bucket = -(-max(map(len, ids)) // 128) * 128
        single = [static_gen.generate(model, x, stop, 30, bucket=bucket, eos_id=tok.eos_token_id) for x in ids]
        batch = static_gen.generate_batch(model, ids, stop, 30, bucket=bucket, eos_id=tok.eos_token_id)
        ok = single == batch
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {tag}: {len(ids)} prompts, lengths {sorted(map(len, ids))}, "
              f"same tokens {sum(x == y for x, y in zip(single, batch))}/{len(ids)}", flush=True)
        del model
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
