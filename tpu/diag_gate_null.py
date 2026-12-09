"""Selectivity pre-check for two gold-free gates (CPU fp32, CCEval Python; buckets only for reporting).
Per item, at the FIRST decode step of the generation prompt:
  null calibration : budget-free top cos(q, k_i) over all cached block identifier tokens, per (key layer, head), for
                     (a) the real prompt and (b) the same prompt with its cross-file block replaced by a block of
                     similar length from another repository (as fix_eval --swap_block). Thresholds per (layer, head)
                     come from the swapped prompts of the calibration fold only (analysis script).
  block shift      : p = next-token distribution with the block, p0 = without it (the in-file part only, CAD's
                     contrast prompt). KL(p || p0), and the mass shift onto tokens that start an identifier of the
                     block: sum_{t in T} p(t) - p0(t), T = first subtokens of the block's identifiers.
Subsample: all xfile and infile items of the 1857, and absent items with md5(id + "s") % 3 == 0.
  PJRT_DEVICE=CPU python tpu/diag_gate_null.py --tag deltanet --layers 13,14,15,16,17,18 --shard 0 --nshard 4
      ->  $RESULTS/gate_null/{tag}.part{shard}.pt
"""
import argparse
import hashlib
import json
import os
import re
import types

import torch

import bench_eval
import fix_eval
import tf_eval
from analyze_fix import bucket, rows
from run_retention import MODELS

R = os.environ.get("RESULTS", "results_tpu")


def ident_pos(tok, text, cl):
    enc = tok(text, return_offsets_mapping=True)
    cb = next((j for j, (x, y) in enumerate(enc.offset_mapping) if x >= cl and j > 0), None)
    if cb is None or not cb < len(enc.input_ids) - 1:
        return None
    pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
    ip = [j for j, p_ in enumerate(pieces) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("▁", ""))
          and p_.replace("▁", "") not in fix_eval.KW]
    return enc, cb, ip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[a.tag])
    model = AutoModelForCausalLM.from_pretrained(MODELS[a.tag], torch_dtype=torch.float32).eval()
    pl = rows(os.path.join(R, "bench", f"{a.tag}_cceval_ctx_full.jsonl"))
    keep = set(open(os.path.join(R, "p1cad_ids", "sol1857.txt")).read().split())
    args = types.SimpleNamespace(mode="vwbb", layers=a.layers, tau=2.0, lam=1.0, m=64, max_cache=2048, beta=0.0,
                                 alpha=0.0, budget="uniform", fake_name=False, forced=True, forced_line=False, c=1.0,
                                 dump=True)
    src = [it for it in bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25") if it["ctx_len"] > 0]
    repo = {}
    for l in open(f"{bench_eval.CCEVAL}/line_completion_rg1_bm25.jsonl"):
        r = json.loads(l); repo[r["metadata"]["task_id"]] = r["metadata"]["repository"]
    blocks = [(it["id"], it["text"][:it["ctx_len"]], len(tok(it["text"][:it["ctx_len"]]).input_ids)) for it in src]
    os.makedirs(os.path.join(R, "gate_null"), exist_ok=True)
    fn = os.path.join(R, "gate_null", f"{a.tag}.part{a.shard}.pt")
    out = torch.load(fn) if os.path.exists(fn) else {}
    k = -1
    for it in src:
        i = it["id"]
        if i not in keep or i not in pl or not pl[i].get("name"):
            continue
        bk = bucket(pl[i])
        if bk == "absent" and int(hashlib.md5((i + "s").encode()).hexdigest(), 16) % 3:
            continue
        k += 1
        if k % a.nshard != a.shard or i in out:
            continue
        if a.limit and k >= a.limit:
            break
        rec = {"bucket": bk}
        cl, text = it["ctx_len"], it["text"]
        n0 = len(tok(text[:cl]).input_ids)
        cand = [(abs(n - n0), int(hashlib.md5((i + "|" + j).encode()).hexdigest(), 16), blk)
                for j, blk, n in blocks if repo[j] != repo[i]]
        swapped = min(cand)[2]
        for name, t, c in (("real", text, cl), ("swap", swapped + text[cl:], len(swapped))):
            r = ident_pos(tok, t, c)
            if r is None:
                break
            enc, cb, ip = r
            batch = [{"_i": 0, "id": i, "gt": "", "ids": enc.input_ids, "gold": [], "cb": cb, "ident_pos": ip, "b_ids": [1]}]
            L = -(-len(enc.input_ids) // 128) * 128
            with torch.no_grad():
                fix_eval.run_batch(model, tok, batch, args, L, L, "cpu", None)
            d = fix_eval.LAST_CFG[0]["dump"]
            rec[name] = {f"L{li}": dd["top_all"][0, 0].half() for li, dd in d.items()}    # top-1 cos per head [H]
            if name == "real":
                with torch.no_grad():
                    lp = torch.log_softmax(model(torch.tensor([enc.input_ids])).logits[0, -1].float(), -1)
                    b_ids = tok(text[cl:]).input_ids
                    l0 = torch.log_softmax(model(torch.tensor([b_ids])).logits[0, -1].float(), -1)
                p, p0 = lp.exp(), l0.exp()
                pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
                starts = {enc.input_ids[j] for j in ip if j == 0 or not re.fullmatch(r"\w+", pieces[j - 1].replace("▁", "")) or pieces[j].startswith("▁")}
                T = torch.tensor(sorted(starts), dtype=torch.long)
                rec["kl"] = float((p * (lp - l0)).sum())
                rec["shift"] = float((p[T] - p0[T]).sum()) if len(T) else 0.0
                rec["cache"] = len(ip)
        if "swap" not in rec:
            continue
        out[i] = rec
        if len(out) % 25 == 0:
            torch.save(out, fn)
            print(a.tag, a.shard, len(out), flush=True)
    torch.save(out, fn)
    print("done", a.tag, a.shard, len(out), flush=True)


if __name__ == "__main__":
    main()
