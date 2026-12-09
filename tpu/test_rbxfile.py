"""RepoBench rbxfile items and the teacher-forced vwb path (CPU fp32).
1. rbxfile.items: 344 cross-file-only targets (Sol: rb_xfile / rb_fix, m-a-p tokenizer).
2. fix_eval forced mode with the correction disabled (tau 2: cos never >= 2) gives the same per-token argmax as one full
   forward over prompt + name (rb_xfile.score), and with tau 0.5 runs and reports prefix / full.
  PJRT_DEVICE=CPU python tpu/test_rbxfile.py --n 4
"""
import argparse
import os
import re
import sys
import types

import torch

import bench_eval
import fix_eval
import rbxfile
import tf_eval
from eval_controlled import continues_identifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
    tok = AutoTokenizer.from_pretrained(m)
    its = list(rbxfile.items(tok, "xfile"))
    bad = 0
    print(f"{'ok  ' if len(its) == 344 else 'FAIL'} rbxfile items: {len(its)} (Sol 344)", flush=True)
    bad += len(its) != 344
    nimp = sum(1 for _ in rbxfile.items(tok, "import"))
    print(f"     rbimport items: {nimp}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float32).eval()
    g = torch.load(os.path.join(os.environ.get("RESULTS", "results_tpu"), "gate", "gdn.pt"))
    shape = next(v for v in g.values() if v is not None).shape          # [layers, heads]
    batch = []
    for it in its[: a.n]:
        enc = tok(it["text"], return_offsets_mapping=True)
        cb = next(j for j, (x, y) in enumerate(enc.offset_mapping) if x >= it["ctx_len"] and j > 0)
        pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
        ip = [j for j, p_ in enumerate(pieces) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("▁", ""))]
        batch.append({"_i": len(batch), "id": it["id"], "gt": it["gt"], "ids": it["ids"][: it["first"]],
                      "gold": it["ids"][it["first"]:], "cb": cb, "ident_pos": ip, "b_ids": [1],
                      "share": torch.rand(shape)})
    L = -(-max(len(b["ids"]) for b in batch) // 128) * 128
    for tau in (2.0, 0.5):
        args = types.SimpleNamespace(mode="vwbb", layers="10,17,18,20,21", tau=tau, lam=1.0, m=64, max_cache=256,
                                     beta=0.0, alpha=0.0, budget="readout", fake_name=False, forced=True)
        got = fix_eval.run_batch(model, tok, batch, args, L, L, "cpu", None)
        if tau == 2.0:
            for b, it in zip(batch, its):
                with torch.no_grad():
                    ref = model(torch.tensor([it["ids"]])).logits[0, it["first"] - 1:].argmax(-1).tolist()
                ok = got[b["_i"]] == ref[: len(b["gold"]) + 1]
                bad += not ok
                print(f"{'ok  ' if ok else 'FAIL'} forced, correction off == full forward ({it['name']}): "
                      f"{got[b['_i']]} vs {ref[: len(b['gold']) + 1]}", flush=True)
        else:
            for b in batch:
                gold, new = b["gold"], got[b["_i"]]
                match = [p == g for p, g in zip(new[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(new[len(gold)]))
                print(f"     tau 0.5: prefix {all(match[1:]) and ended} stats {fix_eval.LAST_STATS[b['_i']]}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
