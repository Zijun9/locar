"""retention.py exactness on real models (CPU fp32): for every linear layer, summing the per-token contributions
(k_s . r_s) u_s over all tokens must give the layer's actual output o_T at the call position. Also prints the
name-write readout share per layer for one example.

  PJRT_DEVICE=CPU python tpu/test_retention.py --models gdn,deltanet,gla
"""
import argparse
import sys
import types

import torch

import fla_torch as FT
import retention
import tf_eval

MODELS = {"gdn": "m-a-p/1.3B-100B-GatedDeltaNet-pure", "deltanet": "m-a-p/1.3B-100B-DeltaNet-pure",
          "gla": "m-a-p/1.3B-100B-GLA-pure"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gdn,deltanet,gla")
    a = ap.parse_args()
    torch.set_num_threads(32)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    worst = 0.0
    for tag in a.models.split(","):
        tok = AutoTokenizer.from_pretrained(MODELS[tag])
        model = AutoModelForCausalLM.from_pretrained(MODELS[tag], torch_dtype=torch.float32).eval()
        args = types.SimpleNamespace(bench="cceval", setting="ctx", subset="xfile", max_len=2048, retrieval="rg1_bm25",
                                     levels="", limit=1, gen=False, lang="python", rb_setting="cross_file_first",
                                     placement="official")
        row, job, _ = tf_eval.build_items(tok, args)[0]
        ids, first = job["ids"], job["first"]
        _, recs = retention.capture_forward(model, ids)
        T = first - 1
        errs = [retention.check_decomposition(r, T) for r in recs]
        rel = max(e / max(m, 1e-9) for e, m in errs)
        worst = max(worst, rel)
        print(f"{tag}: {len(recs)} linear layers, T={T}; max |sum of contributions - o_T| / |o_T| = {rel:.2e}")
        del model
    print("decomposition exact:", worst < 1e-3)
    sys.exit(0 if worst < 1e-3 else 1)


if __name__ == "__main__":
    main()
