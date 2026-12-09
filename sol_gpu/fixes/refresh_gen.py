"""State refresh with real greedy generation on CrossCodeEval (examples with a cross-file block): the localized layers'
recurrent state at the prompt end is mixed with the state right after the cross-file block, (1-b)*S_end + b*S_block,
once, before the last prompt token; then plain greedy decoding with bench_eval's stopping rule. Output rows compatible
with bench_metrics.score_rows. Usage: python refresh_gen.py --model ... --tag gdn --layers 10,17,18,20,21 --beta 0.25"""
import argparse
import copy
import json
import os
import re

import torch

import fla  # noqa: F401
from bench_eval import cceval_items, load_model, stop_fn_factory

OUT = os.path.expanduser("~") + "/project/results/bench_fix"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--only_ids", default="", help="file with one example id per line")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--cad_alpha", type=float, default=0.0, help="also CAD (vs the in-file-only prompt) while the name is generated")
    ap.add_argument("--gate_tau", type=float, default=0.0, help="refresh only if the plain top-1 prob at the name's first token < tau (needs --revert)")
    ap.add_argument("--revert", action="store_true", help="use the refreshed state only while the first identifier is "
                    "generated; afterwards continue from the unrefreshed state fed the same tokens")
    args = ap.parse_args()
    tok, model = load_model(args.model)
    stop = stop_fn_factory(tok, "cceval")
    layers = [int(x) for x in args.layers.split(",")]
    path = f"{OUT}/{args.tag}_refreshgen{'rev' if args.revert else ''}{f'cad{args.cad_alpha:g}' if args.cad_alpha else ''}{f'gate{args.gate_tau:g}' if args.gate_tau else ''}_b{args.beta:g}{args.suffix}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    fout = open(path, "a")
    only = {l.strip() for l in open(args.only_ids)} if args.only_ids else None
    with torch.inference_mode():
        for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
            if it["ctx_len"] == 0 or it["id"] in done or (only and it["id"] not in only):
                continue
            text = it["text"]
            enc = tok(text, return_offsets_mapping=True)
            ids = torch.tensor([enc.input_ids], device="cuda")
            cb = next(j for j, (a, b) in enumerate(enc.offset_mapping) if a >= it["ctx_len"] and j > 0)
            if not cb < ids.shape[1] - 1:
                continue
            kv = model(ids[:, :cb], use_cache=True).past_key_values
            sb = {i: kv.layers[i].state["recurrent_state"].clone() for i in layers}
            kv = model(ids[:, cb:-1], past_key_values=kv, use_cache=True).past_key_values
            plain = copy.deepcopy(kv) if args.revert else None
            for i in layers:
                S = kv.layers[i].state["recurrent_state"]
                kv.layers[i].state["recurrent_state"] = ((1 - args.beta) * S.float() + args.beta * sb[i].float()).to(S.dtype)
            o = model(ids[:, -1:], past_key_values=kv, use_cache=True)
            op = model(ids[:, -1:], past_key_values=plain, use_cache=True) if plain is not None else None
            if args.gate_tau and op is not None and float(torch.softmax(op.logits[0, -1].float(), -1).max()) >= args.gate_tau:
                o, op = op, None  # confident without refresh: decode plainly
            ob = None
            if args.cad_alpha:
                b_ids = tok(text[it["ctx_len"]:], return_tensors="pt").input_ids.cuda()
                ob = model(b_ids, use_cache=True)
            new = []
            for _ in range(50):
                in_name = not new or re.fullmatch(r"\s*\w*", tok.decode(new, skip_special_tokens=True))
                if op is not None and not in_name:
                    o, op = op, None  # name finished: continue from the unrefreshed state
                if ob is not None and not in_name:
                    ob = None
                if ob is not None:
                    a = args.cad_alpha
                    sc = (1 + a) * torch.log_softmax(o.logits[0, -1].float(), -1) - a * torch.log_softmax(ob.logits[0, -1].float(), -1)
                    t = int(sc.argmax())
                else:
                    t = int(o.logits[0, -1].argmax())
                new.append(t)
                if t == tok.eos_token_id or stop(new):
                    break
                x = torch.tensor([[t]], device="cuda")
                o = model(x, past_key_values=o.past_key_values, use_cache=True)
                if op is not None:
                    op = model(x, past_key_values=op.past_key_values, use_cache=True)
                if ob is not None:
                    ob = model(x, past_key_values=ob.past_key_values, use_cache=True)
            p_ids = ids[0].tolist()
            full = tok.decode(p_ids + new, skip_special_tokens=True)
            fout.write(json.dumps({"id": it["id"], "gt": it["gt"], "pred": full[len(tok.decode(p_ids, skip_special_tokens=True)):]}) + "\n")
            fout.flush()
    print(f"[{args.tag} refreshgen] done", flush=True)


if __name__ == "__main__":
    main()
