"""Checks for the fix_eval additions (CPU fp32, a few CrossCodeEval items).
1. CAD on the Transformer keeps one attention KV dict per stream: alpha = 0 gives the plain greedy tokens.
2. vwbb diagnostics: firing counts are reported; --budget random gives the same budget total per layer set;
   --fake_name builds a renamed prompt that differs from the original only inside the cross-file block.
  PJRT_DEVICE=CPU python tpu/test_fix_eval_extra.py --n 3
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
from bench_eval import word_re


def items_for(tok, n, share=None):
    out = []
    for it in bench_eval.cceval_items(tok, "ctx", 1024, "rg1_bm25"):
        if it["ctx_len"] == 0 or not word_re(it["name"]).search(it["text"][:it["ctx_len"]]):
            continue
        if share is not None and share.get(it["id"]) is None:
            continue
        enc = tok(it["text"], return_offsets_mapping=True)
        cb = next(j for j, (x, y) in enumerate(enc.offset_mapping) if x >= it["ctx_len"] and j > 0)
        import re
        pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
        ip = [j for j, p_ in enumerate(pieces) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("▁", ""))]
        d = {"_i": len(out), "id": it["id"], "gt": it["gt"], "ids": enc.input_ids, "cb": cb, "ident_pos": ip,
             "b_ids": tok(it["text"][it["ctx_len"]:]).input_ids, "name": it["name"], "text": it["text"],
             "ctx_len": it["ctx_len"]}
        if share is not None:
            d["share"] = share[it["id"]].float()
        out.append(d)
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    bad = 0

    def check(name, cond, extra=""):
        nonlocal bad
        bad += not cond
        print(f"{'ok  ' if cond else 'FAIL'} {name} {extra}", flush=True)

    # 1. Transformer CAD, alpha 0 == plain
    m = "m-a-p/transformer_1.3B_baseline"
    tok = AutoTokenizer.from_pretrained(m)
    model = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float32).eval()
    stop = bench_eval.stop_fn_factory(tok, "cceval")
    its = items_for(tok, a.n)
    L = -(-max(len(i["ids"]) for i in its) // 128) * 128
    Lb = -(-max(len(i["b_ids"]) for i in its) // 128) * 128
    args = types.SimpleNamespace(mode="cad", layers="", beta=0.0, alpha=0.0)
    got = fix_eval.run_batch(model, tok, its, args, L, Lb, "cpu", stop)
    ref = [static_gen.generate(model, i["ids"], stop, 50, bucket=L, eos_id=tok.eos_token_id) for i in its]
    same = sum(x == y for x, y in zip(got, ref))
    check("transformer CAD alpha=0 == plain", same == len(its), f"{same}/{len(its)}; {tok.decode(got[0])!r}")
    args.alpha = 0.5
    got5 = fix_eval.run_batch(model, tok, its, args, L, Lb, "cpu", stop)
    print("     alpha 0.5:", [tok.decode(g)[:30] for g in got5], flush=True)
    del model

    # 2. GDN vwbb diagnostics
    m = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
    tok = AutoTokenizer.from_pretrained(m)
    model = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float32).eval()
    stop = bench_eval.stop_fn_factory(tok, "cceval")
    share = torch.load(os.path.join(os.environ.get("RESULTS", "results_tpu"), "gate", "gdn.pt"))
    its = items_for(tok, a.n, share)
    for it in its:
        fake = fix_eval._fake(it["name"])
        ftext = word_re(it["name"]).sub(fake, it["text"][:it["ctx_len"]]) + it["text"][it["ctx_len"]:]
        enc = tok(ftext, return_offsets_mapping=True)
        fcl = it["ctx_len"] + len(ftext) - len(it["text"])
        fcb = next(j for j, (x, y) in enumerate(enc.offset_mapping) if x >= fcl and j > 0)
        import re
        fp = tok.convert_ids_to_tokens(enc.input_ids[:fcb])
        it.update(fake=fake, fake_ids=enc.input_ids,
                  fake_ident_pos=[j for j, p_ in enumerate(fp) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("▁", ""))])
        check(f"fake prompt differs only in the block ({it['name']} -> {fake})",
              ftext[fcl:] == it["text"][it["ctx_len"]:] and ftext != it["text"] and fake not in it["text"])
    L = -(-max(max(len(i["ids"]), len(i["fake_ids"])) for i in its) // 128) * 128
    base = dict(mode="vwbb", layers="10,17,18,20,21", tau=0.5, lam=1.0, m=64, max_cache=256, beta=0.0, alpha=0.0)
    res = {}
    for name, kw in (("readout", dict(budget="readout", fake_name=False)), ("random", dict(budget="random", fake_name=False)),
                     ("fake", dict(budget="readout", fake_name=True))):
        args = types.SimpleNamespace(**base, **kw)
        out = fix_eval.run_batch(model, tok, its, args, L, L, "cpu", stop)
        res[name] = (out, list(fix_eval.LAST_STATS))
        print(f"     {name}: {[tok.decode(o)[:30] for o in out]} stats {res[name][1]}", flush=True)
    check("firing stats reported", all("vwb_fired" in s_ and s_["vwb_on"] > 0 for s_ in res["readout"][1]))
    check("fake cache changes the output somewhere or fires differently",
          res["fake"][0] != res["readout"][0] or res["fake"][1] != res["readout"][1])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
