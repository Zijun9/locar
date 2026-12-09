"""fix_eval.run_batch (batched, padded, static) vs the Sol scripts' unbatched logic (sol_gpu/fixes/refresh_gen.py --revert,
sol_gpu/fixes/cad_gen.py --name_only, and their combo), CPU fp32, a few CrossCodeEval items. Generated tokens must match.
  PJRT_DEVICE=CPU python tpu/test_fix_eval.py --tag gdn --n 4
"""
import argparse
import copy
import re
import sys
import types

import torch

import bench_eval
import fix_eval
import tf_eval

MODELS = {"gdn": "m-a-p/1.3B-100B-GatedDeltaNet-pure", "deltanet": "m-a-p/1.3B-100B-DeltaNet-pure",
          "gla": "m-a-p/1.3B-100B-GLA-pure"}


def sol_reference(model, tok, it, mode, layers, beta, alpha, stop):
    """Line-by-line port of refresh_gen.py (--revert, --cad_alpha) and cad_gen.py (--name_only), cuda -> cpu."""
    ids = torch.tensor([it["ids"]])
    refresh = mode in ("refresh", "combo")
    with torch.no_grad():
        kv = model(ids[:, :it["cb"]], use_cache=True).past_key_values
        sb = {i: kv.layers[i].state["recurrent_state"].clone() for i in layers}
        kv = model(ids[:, it["cb"]:-1], past_key_values=kv, use_cache=True).past_key_values
        plain = copy.deepcopy(kv)
        if refresh:
            for i in layers:
                S = kv.layers[i].state["recurrent_state"]
                kv.layers[i].state["recurrent_state"] = ((1 - beta) * S.float() + beta * sb[i].float()).to(S.dtype)
        o = model(ids[:, -1:], past_key_values=kv, use_cache=True)
        op = model(ids[:, -1:], past_key_values=plain, use_cache=True)
        if not refresh:
            o, op = op, None
        ob = model(torch.tensor([it["b_ids"]]), use_cache=True) if mode in ("cad", "combo") else None
        new = []
        for _ in range(50):
            in_name = not new or re.fullmatch(r"\s*\w*", tok.decode(new, skip_special_tokens=True))
            if op is not None and not in_name:
                o, op = op, None
            if ob is not None and not in_name:
                ob = None
            if ob is not None:
                sc = (1 + alpha) * torch.log_softmax(o.logits[0, -1].float(), -1) - alpha * torch.log_softmax(ob.logits[0, -1].float(), -1)
                t = int(sc.argmax())
            else:
                t = int(o.logits[0, -1].argmax())
            new.append(t)
            if t == tok.eos_token_id or stop(new):
                break
            x = torch.tensor([[t]])
            o = model(x, past_key_values=o.past_key_values, use_cache=True)
            if op is not None:
                op = model(x, past_key_values=op.past_key_values, use_cache=True)
            if ob is not None:
                ob = model(x, past_key_values=ob.past_key_values, use_cache=True)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gdn")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(48)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[a.tag])
    model = AutoModelForCausalLM.from_pretrained(MODELS[a.tag], torch_dtype=torch.float32).eval()
    stop = bench_eval.stop_fn_factory(tok, "cceval")
    items = []
    for it in bench_eval.cceval_items(tok, "ctx", 1024, "rg1_bm25"):
        if it["ctx_len"] == 0:
            continue
        enc = tok(it["text"], return_offsets_mapping=True)
        cb = next(j for j, (x, y) in enumerate(enc.offset_mapping) if x >= it["ctx_len"] and j > 0)
        items.append({"ids": enc.input_ids, "cb": cb, "b_ids": tok(it["text"][it["ctx_len"]:]).input_ids})
        if len(items) >= a.n:
            break
    bad = 0
    for mode in ("refresh", "cad", "combo"):
        args = types.SimpleNamespace(mode=mode, layers="10,17,18,20,21", beta=0.3, alpha=0.5)
        L = -(-max(len(i["ids"]) for i in items) // 128) * 128
        Lb = -(-max(len(i["b_ids"]) for i in items) // 128) * 128
        got = fix_eval.run_batch(model, tok, items, args, L, Lb, "cpu", stop)
        ref = [sol_reference(model, tok, it, mode, [10, 17, 18, 20, 21], 0.3, 0.5, stop) for it in items]
        same = sum(x == y for x, y in zip(got, ref))
        bad += same != len(items)
        print(f"{'ok  ' if same == len(items) else 'FAIL'} {a.tag} {mode}: {same}/{len(items)} identical; "
              f"e.g. {tok.decode(got[0])[:40]!r} vs {tok.decode(ref[0])[:40]!r}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
