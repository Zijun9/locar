"""Cost of the cache read-out on one TPU chip (GDN 1.3B, bf16, batch 1): extra memory of the cache, prefill latency and
per-token decode latency with and without the read-out, against the recurrent state size and the KV cache a
Transformer of the same width would keep for the same prompt.

Memory is computed from shapes: cache = sum over read-out layers of P x H x (d_k + d_v) x 4 bytes (fp32, P = cached
identifier tokens), state = layers x H x d_k x d_v x 4 bytes, Transformer KV = layers x 2 x T x hidden x 2 bytes (bf16).
Latency: wall time with a device sync after the prefill and after every decode step; "off" replaces the read-out hook by
the identity (no extra compute), "on" is the deployed read-out (vwbb, tau 0.5). Each prompt bucket is warmed up first so
compilation is excluded.
  python tpu/cost_readout.py --n 48   ->  $RESULTS/cost_readout.md
"""
import argparse
import json
import os
import re
import statistics as st
import time
import types

import torch

import fix_eval
import fla_torch as FT
import tf_eval

R = os.environ.get("RESULTS", "results_tpu")
LAYERS = [10, 17, 18, 20, 21]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--xla_cache", default="")
    ap.add_argument("--tag", default="gdn", help="only names the queue log")
    a = ap.parse_args()
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    if a.xla_cache:
        xr.initialize_cache(os.path.expanduser(a.xla_cache), readonly=False)
    dev = torch_xla.device()
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
    tok = AutoTokenizer.from_pretrained(m)
    model = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.bfloat16).eval().to(dev)
    cfgm = model.config
    share = torch.load(os.path.join(R, "gate", "gdn.pt"))
    items = []
    for it in tf_eval.bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25"):
        if not it["ctx_len"] or share.get(it["id"]) is None:
            continue
        enc = tok(it["text"], return_offsets_mapping=True)
        cb = next((j for j, (x, y) in enumerate(enc.offset_mapping) if x >= it["ctx_len"] and j > 0), None)
        if cb is None:
            continue
        pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
        ip = [j for j, p_ in enumerate(pieces) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("▁", ""))
              and p_.replace("▁", "") not in fix_eval.KW]
        items.append({"_i": 0, "id": it["id"], "gt": it["gt"], "ids": enc.input_ids, "cb": cb, "ident_pos": ip,
                      "b_ids": [1], "share": share[it["id"]].float()})
        if len(items) >= a.n:
            break
    args = types.SimpleNamespace(mode="vwbb", layers=",".join(map(str, LAYERS)), tau=0.5, lam=1.0, m=64, max_cache=256,
                                 beta=0.0, alpha=0.0, budget="readout", fake_name=False, forced=False, forced_line=False,
                                 c=1.0, on_rule="first")
    never = lambda new: False
    orig = FT._vwb
    ident = lambda kind, q, k, v, o, S, scale: o
    buckets = [512, 1024, 1536, 2048]

    def timed(it, on, L):
        FT._vwb = orig if on else ident
        try:
            # prefill alone (with the cache capture when on)
            t0 = time.perf_counter()
            extra = None
            if on:
                P = args.max_cache
                pos = torch.zeros(1, P, dtype=torch.long); pm = torch.zeros(1, P)
                ip = it["ident_pos"][-P:]
                pos[0, : len(ip)] = torch.tensor(ip, dtype=torch.long); pm[0, : len(ip)] = 1
                extra = {"vwb": {"layers": set(LAYERS), "pos": pos.to(dev), "pmask": pm.to(dev), "mode": "vwbb",
                                 "tau": 0.5, "lam": 1.0, "m": 64, "on": torch.zeros(1, device=dev), "c": 1.0}, "li": 0}
            with torch.no_grad():
                lg, _ = fix_eval.prefill(model, [it["ids"]], [len(it["ids"]) - 1], L, tok.eos_token_id, dev, extra=extra)
                lg.sum().item()
            t_pre = time.perf_counter() - t0
            FT.CTX.clear()
            # full run: prefill + decode of `steps` tokens (stop rule disabled)
            t0 = time.perf_counter()
            with torch.no_grad():
                new = fix_eval.run_batch_vwb(model, tok, [it], args, L, dev, never)
            xm.wait_device_ops()
            t_all = time.perf_counter() - t0
            return t_pre, (t_all - t_pre) / max(1, len(new[0])), len(new[0])
        finally:
            FT._vwb = orig
            FT.CTX.clear()

    rows = []
    warm = set()
    for it in items:
        L = tf_eval.bucket_len(len(it["ids"]), buckets)
        if L not in warm:
            for on in (False, True):
                timed(it, on, L); timed(it, on, L)
            warm.add(L)
        off = timed(it, False, L); on = timed(it, True, L)
        H = cfgm.num_heads
        dk = cfgm.head_dim                                   # fla GatedDeltaNet: head_k_dim = head_dim
        dv = int(cfgm.head_dim * cfgm.expand_v)              # head_v_dim = head_dim * expand_v
        P = min(256, len(it["ident_pos"]))
        rows.append({"id": it["id"], "T": len(it["ids"]), "L": L, "P": P, "pre_off": off[0], "pre_on": on[0],
                     "tok_off": off[1], "tok_on": on[1], "ntok": on[2],
                     "cache_bytes": len(LAYERS) * P * H * (dk + dv) * 4,
                     "cache_bytes_padded": len(LAYERS) * 256 * H * (dk + dv) * 4,
                     "state_bytes": cfgm.num_hidden_layers * H * dk * dv * 4,
                     "kv_bytes_T": cfgm.num_hidden_layers * 2 * len(it["ids"]) * cfgm.hidden_size * 2})
        print(rows[-1], flush=True)
    json.dump(rows, open(os.path.join(R, "cost_readout.json"), "w"))
    md = lambda k: st.median(r[k] for r in rows)
    out = ["# Cost of the cache read-out (GDN 1.3B, one TPU v4 chip, bf16, batch 1)\n",
           f"{len(rows)} CCEval items with a cross-file block; median prompt {md('T'):.0f} tokens; median cached tokens {md('P'):.0f}.\n",
           "| quantity | median |\n|---|---|",
           f"| cache, cached entries only (5 layers, fp32 k and v) | {md('cache_bytes') / 1e6:.2f} MB |",
           f"| cache as allocated (256 slots, static shape) | {md('cache_bytes_padded') / 1e6:.2f} MB |",
           f"| recurrent state, all 24 layers (fp32) | {md('state_bytes') / 1e6:.2f} MB |",
           f"| Transformer KV cache for the same prompt (24 layers, hidden {cfgm.hidden_size}, bf16) | {md('kv_bytes_T') / 1e6:.2f} MB |",
           f"| prefill, read-out off | {1e3 * md('pre_off'):.1f} ms |",
           f"| prefill, read-out on (cache capture) | {1e3 * md('pre_on'):.1f} ms |",
           f"| decode per token, read-out off | {1e3 * md('tok_off'):.2f} ms |",
           f"| decode per token, read-out on | {1e3 * md('tok_on'):.2f} ms |",
           "", "Latency includes a host round trip per step (the evaluation loop's argmax on the host), so it is an upper bound "
           "on the absolute per-token time; the on/off difference is the read-out's cost."]
    open(os.path.join(R, "cost_readout.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
