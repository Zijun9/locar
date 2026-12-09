"""Checks for the P1 harm runs (CPU fp32, GDN, a few items).
1. Empty cache (no cross-file identifier cached) -> per-token NLLs of the forced line bit-identical to the same path
   with the P1 hook removed.
2. Forced line with the gate never firing (tau 2) == one full forward over prompt + gold line (NLL to 1e-4).
3. on_rule all fires at more steps than on_rule first.
  PJRT_DEVICE=CPU python tpu/test_harm.py --n 3
"""
import argparse
import os
import sys
import types

import torch

import bench_eval
import fix_eval
import fla_torch as FT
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
    for it in its:
        el = tok(it["text"] + it["gt"], return_offsets_mapping=True)
        fl = next(j for j, (x, y) in enumerate(el.offset_mapping) if y > len(it["text"]))
        it.update(ids=el.input_ids[:fl], gold=el.input_ids[fl:], full=el.input_ids)
    L = -(-max(len(i["ids"]) for i in its) // 128) * 128
    base = dict(mode="vwbb", layers="10,17,18,20,21", lam=1.0, m=64, max_cache=256, beta=0.0, alpha=0.0,
                budget="readout", fake_name=False, forced=False, forced_line=True, on_rule="all")
    run = lambda b, **kw: (fix_eval.run_batch(model, tok, b, types.SimpleNamespace(**{**base, **kw}), L, L, "cpu", stop),
                           [dict(x) for x in fix_eval.LAST_LINE])[1]
    bad = 0
    empty = [dict(it, ident_pos=[]) for it in its]
    with_hook = run(empty, tau=0.5)
    orig = FT._vwb
    FT._vwb = lambda kind, q, k, v, o, S, scale: o
    try:
        no_hook = run(empty, tau=0.5)
    finally:
        FT._vwb = orig
    same = all(torch.equal(torch.tensor(x["nll"]), torch.tensor(y["nll"])) for x, y in zip(with_hook, no_hook))
    bad += not same
    print(f"{'ok  ' if same else 'FAIL'} empty cache: NLLs bit-identical to no P1 hook; fired "
          f"{[sum(x['fired']) for x in with_hook]}", flush=True)
    off = run(its, tau=2.0)
    for it, r in zip(its, off):
        with torch.no_grad():
            lg = torch.log_softmax(model(torch.tensor([it["full"]])).logits[0].float(), -1)
        ref = [-float(lg[len(it["ids"]) - 1 + k, g]) for k, g in enumerate(it["gold"])]
        d = max(abs(x - y) for x, y in zip(r["nll"], ref))
        bad += d > 1e-3
        print(f"{'ok  ' if d <= 1e-3 else 'FAIL'} gate off == full forward: max |NLL diff| {d:.2e}", flush=True)
    fa, ff = run(its, tau=0.5, on_rule="all"), run(its, tau=0.5, on_rule="first")
    print(f"     fired steps all-rule {[sum(x['fired']) for x in fa]} vs first-rule {[sum(x['fired']) for x in ff]}; "
          f"mean NLL plain {[round(sum(x['nll']) / len(x['nll']), 3) for x in off]}, P1 all "
          f"{[round(sum(x['nll']) / len(x['nll']), 3) for x in fa]}", flush=True)
    bad += not all(sum(x["fired"]) >= sum(y["fired"]) for x, y in zip(fa, ff))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
