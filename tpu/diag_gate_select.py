"""Gate selectivity diagnostic (CPU fp32, gold-free inputs; buckets come from the scored plain run and are used only to
report). For every item, run the cache read-out setup (vwbb, the model's key layers, read-out-share budget, uncapped
cache) on the generation prompt through the FIRST decode step and dump, per (key layer, head), the cos(q, k_i)
statistics of the budgeted cache entries: n, mean, std, the 8 largest values. From the dump any gate can be evaluated
offline without rerunning the model:
  fixed gate    : entry passes if cos >= tau
  relative gate : entry passes if cos >= max(tau_floor, mean + z * std)  (z-score within the item's own entries)
Used for (1) DeltaNet RepoBench vs CCEval (why the read-out goes negative on RB) and (2) choosing a relative gate that
fires on xfile but not on absent items (fla-hub DN fires on ~100% with tau 0.5).
  PJRT_DEVICE=CPU python tpu/diag_gate_select.py --tag deltanet --bench cceval --layers 13,15,16,17,18 \\
      --shard 0 --nshard 4 --threads 12        ->  $RESULTS/gate_select/{tag}_{bench}.part{shard}.pt
"""
import argparse
import os
import re
import types

import torch

import bench_eval
import fix_eval
import tf_eval
from run_retention import MODELS

R = os.environ.get("RESULTS", "results_tpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bench", default="cceval", choices=["cceval", "rbxfile"])
    ap.add_argument("--layers", required=True)
    ap.add_argument("--only_ids", default="")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[a.tag])
    model = AutoModelForCausalLM.from_pretrained(MODELS[a.tag], torch_dtype=torch.float32).eval()
    share = torch.load(os.path.join(R, "gate", f"{a.tag}{'' if a.bench == 'cceval' else '_' + a.bench}.pt"))
    only = set(open(a.only_ids).read().split()) if a.only_ids else None
    args = types.SimpleNamespace(mode="vwbb", layers=a.layers, tau=0.5, lam=1.0, m=64, max_cache=2048, beta=0.0,
                                 alpha=0.0, budget="readout", fake_name=False, forced=True, forced_line=False, c=1.0,
                                 dump=True)
    if a.bench == "cceval":
        src = bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25")
    else:
        import rbxfile
        src = rbxfile.items(tok, "xfile")
    kw = fix_eval.KW
    os.makedirs(os.path.join(R, "gate_select"), exist_ok=True)
    fn = os.path.join(R, "gate_select", f"{a.tag}_{a.bench}.part{a.shard}.pt")
    out = torch.load(fn) if os.path.exists(fn) else {}
    k = -1
    for it in src:
        if it["ctx_len"] == 0 or (only and it["id"] not in only) or share.get(it["id"]) is None:
            continue
        k += 1
        if k % a.nshard != a.shard or it["id"] in out:
            continue
        if a.limit and k >= a.limit:
            break
        enc = tok(it["text"], return_offsets_mapping=True)
        cb = next((j for j, (x, y) in enumerate(enc.offset_mapping) if x >= it["ctx_len"] and j > 0), None)
        if cb is None or not cb < len(enc.input_ids) - 1:
            continue
        pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
        ip = [j for j, p_ in enumerate(pieces) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("▁", ""))
              and p_.replace("▁", "") not in kw]
        batch = [{"_i": 0, "id": it["id"], "gt": "", "ids": enc.input_ids, "gold": [], "cb": cb, "ident_pos": ip,
                  "b_ids": [1], "share": share[it["id"]].float()}]
        L = -(-len(enc.input_ids) // 128) * 128
        with torch.no_grad():
            fix_eval.run_batch(model, tok, batch, args, L, L, "cpu", None)
        d = fix_eval.LAST_CFG[0]["dump"]
        out[it["id"]] = {"cache": len(ip), "block_tok": cb,
                         **{f"L{li}": {kk: v[0].half() for kk, v in dd.items()} for li, dd in d.items()}}
        if len(out) % 25 == 0:
            torch.save(out, fn)
            print(a.tag, a.bench, a.shard, len(out), flush=True)
    torch.save(out, fn)
    print("done", a.tag, a.bench, a.shard, len(out), flush=True)


if __name__ == "__main__":
    main()
