"""static_gen.generate (padded prefill + static KV buffers) vs HF model.generate on the normal fla cache path, CPU fp32,
on the first N CrossCodeEval prompts. Tokens should be identical.

  PJRT_DEVICE=CPU python tpu/test_static_gen.py --models transformer,gdn,gla,deltanet,gdn_h3 --n 4
"""
import argparse
import sys

import torch

import fla_torch as FT
import static_gen
import tf_eval  # noqa: F401  (paths, patch)
import bench_eval

MODELS = {"transformer": "m-a-p/transformer_1.3B_baseline", "gdn": "m-a-p/1.3B-100B-GatedDeltaNet-pure",
          "gla": "m-a-p/1.3B-100B-GLA-pure", "deltanet": "m-a-p/1.3B-100B-DeltaNet-pure",
          "gdn_h3": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1", "gdn_h12": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="transformer,gdn")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(64)
    tf_eval.env_paths("python")
    bad = 0
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    for tag in a.models.split(","):
        tok = AutoTokenizer.from_pretrained(MODELS.get(tag, tag))
        model = AutoModelForCausalLM.from_pretrained(MODELS.get(tag, tag), torch_dtype=torch.float32).eval()
        stop = bench_eval.stop_fn_factory(tok, "cceval")
        for i, it in enumerate(bench_eval.cceval_items(tok, "ctx", 1024, "rg1_bm25")):
            if i >= a.n:
                break
            ids = tok(it["text"]).input_ids  # (no attention_mask below: an all-ones mask sends fla into its varlen path, same result)
            inp = torch.tensor([ids])

            class S(StoppingCriteria):
                def __call__(self, input_ids, scores, **kw):
                    return stop(input_ids[0, inp.shape[1]:].tolist())
            with torch.no_grad():
                g = model.generate(inp, max_new_tokens=50, do_sample=False,
                                   stopping_criteria=StoppingCriteriaList([S()]), pad_token_id=tok.eos_token_id)
            ref = g[0, inp.shape[1]:].tolist()
            out = static_gen.generate(model, ids, stop, 50, bucket=-(-len(ids) // 256) * 256 + 64, eos_id=tok.eos_token_id)
            ok = out == ref
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {tag} #{i} n={len(ids)} gen {len(out)} tok: {tok.decode(out)[:60]!r}"
                  + ("" if ok else f" | ref {tok.decode(ref)[:60]!r}"))
        del model
    print("mismatches:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
