"""P1 + CAD (fix_eval vwb modes with --alpha): with the P1 gate never firing (tau 2) it must equal the CAD-only path
(run_batch mode cad, Sol-equivalent); with alpha ~ 0 it must equal P1 alone. CPU fp32, GDN, a few items.
  PJRT_DEVICE=CPU python tpu/test_p1cad.py --n 3
"""
import argparse
import os
import sys
import types

import torch

import bench_eval
import fix_eval
import tf_eval
from test_fix_eval_extra import items_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(16)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
    tok = AutoTokenizer.from_pretrained(m)
    model = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float32).eval()
    stop = bench_eval.stop_fn_factory(tok, "cceval")
    share = torch.load(os.path.join(os.environ.get("RESULTS", "results_tpu"), "gate", "gdn.pt"))
    its = items_for(tok, a.n, share)
    L = -(-max(len(i["ids"]) for i in its) // 128) * 128
    Lb = -(-max(len(i["b_ids"]) for i in its) // 128) * 128
    base = dict(mode="vwbb", layers="10,17,18,20,21", lam=1.0, m=64, max_cache=256, beta=0.0, budget="readout",
                fake_name=False, forced=False)
    run = lambda **kw: fix_eval.run_batch(model, tok, its, types.SimpleNamespace(**{**base, **kw}), L, Lb, "cpu", stop)
    cad = fix_eval.run_batch(model, tok, its, types.SimpleNamespace(mode="cad", layers="", beta=0.0, alpha=0.5), L, Lb,
                             "cpu", stop)
    bad = 0
    for name, got, ref in (("tau 2 + alpha 0.5 == CAD only", run(tau=2.0, alpha=0.5), cad),
                           ("tau 0.5 + alpha 1e-6 == P1 only", run(tau=0.5, alpha=1e-6), run(tau=0.5, alpha=0.0))):
        same = sum(x == y for x, y in zip(got, ref))
        bad += same != len(its)
        print(f"{'ok  ' if same == len(its) else 'FAIL'} {name}: {same}/{len(its)} "
              f"{[tok.decode(g)[:25] for g in got]} vs {[tok.decode(g)[:25] for g in ref]}", flush=True)
    print("     P1 + CAD 0.5:", [tok.decode(g)[:30] for g in run(tau=0.5, alpha=0.5)])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
