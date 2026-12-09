"""Teacher-forced CAD in fix_eval (vwb modes, --forced, --alpha): with the P1 gate off (tau 2) the per-token argmax equals
rb_fix.py's (1+a) logp(prompt + name) - a logp(in-file + line prefix + name), from two full forwards. CPU fp32, GDN.
  PJRT_DEVICE=CPU python tpu/test_forced_cad.py --n 3
"""
import argparse
import os
import re
import sys
import types

import torch

import fix_eval
import rbxfile
import tf_eval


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
    g = torch.load(os.path.join(os.environ.get("RESULTS", "results_tpu"), "gate", "gdn.pt"))
    shape = next(v for v in g.values() if v is not None).shape
    its = list(rbxfile.items(tok, "xfile"))[: a.n]
    batch = []
    for it in its:
        enc = tok(it["text"], return_offsets_mapping=True)
        cb = next(j for j, (x, y) in enumerate(enc.offset_mapping) if x >= it["ctx_len"] and j > 0)
        pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
        ip = [j for j, p_ in enumerate(pieces) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("▁", ""))]
        batch.append({"_i": len(batch), "id": it["id"], "gt": it["gt"], "ids": it["ids"][: it["first"]],
                      "gold": it["ids"][it["first"]:], "cb": cb, "ident_pos": ip, "b_ids": tok(it["b_text"]).input_ids,
                      "share": torch.rand(shape)})
    L = -(-max(len(b["ids"]) for b in batch) // 128) * 128
    Lb = -(-max(len(b["b_ids"]) for b in batch) // 128) * 128
    args = types.SimpleNamespace(mode="vwbb", layers="10,17,18,20,21", tau=2.0, lam=1.0, m=64, max_cache=256, beta=0.0,
                                 alpha=0.25, budget="readout", fake_name=False, forced=True, forced_line=False, c=1.0)
    got = fix_eval.run_batch(model, tok, batch, args, L, Lb, "cpu", None)
    bad = 0
    for b, it in zip(batch, its):
        with torch.no_grad():
            lp = torch.log_softmax(model(torch.tensor([it["ids"]])).logits[0, it["first"] - 1:].float(), -1)
            encb = tok(it["b_text"] + it["name"], return_offsets_mapping=True)
            spb = [j for j, (x, y) in enumerate(encb.offset_mapping) if y > len(it["b_text"])]
            lpb = torch.log_softmax(model(torch.tensor([encb.input_ids])).logits[0, spb[0] - 1:].float(), -1)
        ref = (1.25 * lp - 0.25 * lpb).argmax(-1).tolist()[: len(b["gold"]) + 1]
        ok = got[b["_i"]] == ref
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {it['name']}: {got[b['_i']]} vs {ref}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
