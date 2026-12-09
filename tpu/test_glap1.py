"""GLA-consistent P1 (fix_eval glaa / glac): c = 0 gives the plain greedy tokens; c > 0 runs and fires. CPU fp32.
  PJRT_DEVICE=CPU python tpu/test_glap1.py --n 3
"""
import argparse
import os
import sys
import types

import torch

import bench_eval
import fix_eval
import static_gen
import tf_eval
from test_fix_eval_extra import items_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(16)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = "m-a-p/1.3B-100B-GLA-pure"
    tok = AutoTokenizer.from_pretrained(m)
    model = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float32).eval()
    stop = bench_eval.stop_fn_factory(tok, "cceval")
    share = torch.load(os.path.join(os.environ.get("RESULTS", "results_tpu"), "gate", "gla.pt"))
    its = items_for(tok, a.n, share)
    L = -(-max(len(i["ids"]) for i in its) // 128) * 128
    plain = [static_gen.generate(model, i["ids"], stop, 50, bucket=L, eos_id=tok.eos_token_id) for i in its]
    bad = 0
    for mode in ("glaa", "glac"):
        for c in (0.0, 0.5):
            args = types.SimpleNamespace(mode=mode, layers="12,13,19,20,21", tau=0.5, lam=1.0, m=64, max_cache=256,
                                         beta=0.0, alpha=0.0, budget="readout", fake_name=False, forced=False, c=c)
            got = fix_eval.run_batch(model, tok, its, args, L, L, "cpu", stop)
            same = sum(x == y for x, y in zip(got, plain))
            ok = same == len(its) if c == 0 else all(s_.get("vwb_on", 0) > 0 for s_ in fix_eval.LAST_STATS)
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {mode} c={c}: same as plain {same}/{len(its)}; "
                  f"{[tok.decode(g)[:25] for g in got]} stats {fix_eval.LAST_STATS}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
