"""Why is GDN P1 weaker on RepoBench rbxfile than on CrossCodeEval xfile? CPU fp32 diagnostic (DIAGNOSTIC: uses the
gold name to locate its tokens). For each item of both sets, run P1 (vwbb tau 0.5, layers 10,17,18,20,21, the TPU
budget) teacher-forced through the first name token and record:
  - cache size (identifier tokens of the block, capped at 256) and block length (tokens);
  - whether a token of the gold name's block occurrences is cached, and whether one is selected within budget in any
    key layer / head (sel_by_layer at the first decode step);
  - distance (tokens) from the last mention of the name in the block to the call;
  - plain first-subtoken accuracy (argmax at the call position == the name's first token, P1 off).
Gate firing during the first identifier comes from the TPU runs (vwb_fired / vwb_on rows).
  PJRT_DEVICE=CPU python tpu/diag_rb_vs_cc.py --threads 32   ->  $RESULTS/diag_rb_vs_cc.json / .md
"""
import argparse
import json
import os
import re
import types

import torch

import bench_eval
import fix_eval
import rbxfile
import tf_eval
from bench_eval import word_re

R = os.environ.get("RESULTS", "results_tpu")
LAYERS = [10, 17, 18, 20, 21]


def cc_items(tok):
    for it in bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25"):
        cl, name, text = it["ctx_len"], it["name"], it["text"]
        if not cl or not name or not word_re(name).search(text[:cl]) or word_re(name).search(text[cl:]):
            continue
        enc = tok(text + name, return_offsets_mapping=True)
        span = [j for j, (a, b) in enumerate(enc.offset_mapping) if b > len(text)]
        if len(span) < 2 or enc.offset_mapping[span[-1]][1] != len(text) + len(name):
            continue
        yield {"id": it["id"], "name": name, "text": text, "ctx_len": cl, "ids": enc.input_ids, "first": span[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
    tok = AutoTokenizer.from_pretrained(m)
    model = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float32).eval()
    gates = {"cc": torch.load(os.path.join(R, "gate", "gdn.pt")), "rb": torch.load(os.path.join(R, "gate", "gdn_rbxfile.pt"))}
    args = types.SimpleNamespace(mode="vwbb", layers=",".join(map(str, LAYERS)), tau=0.5, lam=1.0, m=64, max_cache=256,
                                 beta=0.0, alpha=0.0, budget="readout", fake_name=False, forced=True, forced_line=False, c=1.0)
    out = []
    fn = os.path.join(R, "diag_rb_vs_cc.json" if a.nshard == 1 else f"diag_rb_vs_cc.part{a.shard}.json")
    k = -1
    for set_name, src in (("cc", cc_items(tok)), ("rb", rbxfile.items(tok, "xfile"))):
        for n, it in enumerate(src):
            if a.limit and n >= a.limit:
                break
            k += 1
            if k % a.nshard != a.shard:
                continue
            sh = gates[set_name].get(it["id"])
            if sh is None:
                continue
            text, cl, name = it["text"], it["ctx_len"], it["name"]
            enc = tok(text, return_offsets_mapping=True)
            cb = next((j for j, (x, y) in enumerate(enc.offset_mapping) if x >= cl and j > 0), None)
            if cb is None:
                continue
            pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
            ip = [j for j, p_ in enumerate(pieces) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("▁", ""))
                  and p_.replace("▁", "") not in fix_eval.KW]
            spans = [(mm.start(), mm.end()) for mm in word_re(name).finditer(text[:cl])]
            name_tok = {j for j, (x, y) in enumerate(enc.offset_mapping[:cb]) for s, e in spans if x < e and y > s}
            ipc = ip[-256:]
            first = it["first"]
            last_mention = max(name_tok) if name_tok else None
            batch = [{"_i": 0, "id": it["id"], "gt": "", "ids": it["ids"][:first], "gold": it["ids"][first:first + 1],
                      "cb": cb, "ident_pos": ip, "b_ids": [1], "share": sh.float()}]
            L = -(-first // 128) * 128
            with torch.no_grad():
                new = fix_eval.run_batch(model, tok, batch, args, L, L, "cpu", None)
                cfg = fix_eval.LAST_CFG[0]
                sel_any = False; sel_n = 0
                for li in LAYERS:
                    sel = cfg["sel_by_layer"].get(li)
                    if sel is None:
                        continue
                    picked = sel[0].sum(-1) > 0                                     # [P] any head selected
                    sel_n += int(sel[0].sum())
                    sel_any |= any(ipc[p] in name_tok for p in range(len(ipc)) if bool(picked[p]))
                # plain first-subtoken: one forward over the prompt
                lg = model(torch.tensor([it["ids"][:first]])).logits[0, -1]
            out.append({"set": set_name, "id": it["id"], "cache": len(ipc), "block_tok": cb,
                        "name_cached": any(p in name_tok for p in ipc), "name_selected": bool(sel_any),
                        "selected_entries": sel_n, "dist": (first - 1 - last_mention) if last_mention is not None else None,
                        "plain_first_ok": int(lg.argmax()) == it["ids"][first], "p1_first_ok": new[0][0] == it["ids"][first]})
            if len(out) % 50 == 0:
                print(set_name, len(out), flush=True)
                json.dump(out, open(fn, "w"))
    json.dump(out, open(fn, "w"))
    print("done", len(out), flush=True)


if __name__ == "__main__":
    main()
