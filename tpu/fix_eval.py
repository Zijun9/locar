"""Inference-time fixes on TPU, batched and static-shaped: the Sol scripts sol_gpu/fixes/refresh_gen.py (--revert) and
sol_gpu/fixes/cad_gen.py (--name_only), same rules, same output rows (id, gt, pred) for bench_metrics.score_rows.

  refresh : the recurrent state of the chosen layers after the prompt minus its last token is mixed with the state
            right after the cross-file block, (1-b) S_end + b S_block; the last prompt token and the first identifier
            are decoded from the mixed state, the rest of the line from the unmixed state fed the same tokens
  cad     : while the first identifier is generated, score (1+a) logp(. | prompt) - a logp(. | in-file part only)
  combo   : both (the CAD contrast is taken against the refreshed stream)
"In the first identifier" = nothing generated yet, or the generated text so far matches \\s*\\w* (as on Sol).
Only items with a cross-file block. Output: $RESULTS/bench_fix/{tag}_{mode}{suffix}.jsonl (resumable).

  python tpu/fix_eval.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --mode combo --layers 10,17,18,20,21 \\
      --beta 0.1 --alpha 0.25 --only_ids sol_gpu/results/fixes/cad_test_ids.txt --suffix _devpick
"""
import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "lib"), os.path.join(HERE, "..", "lib", "shims")]

import keyword  # noqa: E402

import torch  # noqa: E402

KW = set(keyword.kwlist)
JAVA_KW = set("""abstract assert boolean break byte case catch char class const continue default do double else enum
extends final finally float for goto if implements import instanceof int interface long native new package private
protected public return short static strictfp super switch synchronized this throw throws transient try void volatile
while true false null var record yield""".split())

import fla_torch as FT  # noqa: E402

FT.patch_fla()
import bench_eval  # noqa: E402
from bench_eval import word_re  # noqa: E402
import tf_eval  # noqa: E402


def _fake(name):
    """Renamed identifier for the fake-name control: rot13 on letters, digits shifted by 5 (same length)."""
    out = []
    for c in name:
        if c.isalpha():
            base = ord("a") if c.islower() else ord("A")
            out.append(chr((ord(c) - base + 13) % 26 + base))
        elif c.isdigit():
            out.append(str((int(c) + 5) % 10))
        else:
            out.append(c)
    f = "".join(out)
    return f if f != name else name + "_x"


def _sync():
    import torch_xla.core.xla_model as xm
    xm.mark_step()


def prefill(model, ids_list, valid, L, pad, dev, extra=None):
    """Right-padded prefill of a batch; recurrent / conv states stop at valid[b] tokens. Returns (logits, pkv)."""
    x = torch.full((len(ids_list), L), pad, dtype=torch.long)
    for b, ids in enumerate(ids_list):
        x[b, : len(ids)] = torch.tensor(ids)
    FT.CTX.clear()
    FT.CTX.update(valid_len=torch.tensor(valid, device=dev), positions=torch.arange(L, device=dev), kv={}, kv_len=L + 64)
    if extra:
        FT.CTX.update(extra)
    if BKM[0] is not None:     # v2 branch / v3 read-out: block identifier key mask, padded to the KV buffer length
        FT.CTX["bkm"] = torch.nn.functional.pad(BKM[0], (0, L + 64 - BKM[0].shape[1])).to(dev)
    if LRO_MOD[0] is not None:  # v3 learned read-out: fresh per prefill (holds the block key cache for decoding)
        FT.CTX["lro"] = LRO_MOD[0].ctx(); FT.CTX["lli"] = 0
    out = model(x.to(dev), use_cache=True)
    FT.CTX.pop("valid_len")
    return out.logits, out.past_key_values


LRO_MOD = [None]   # v3 attn_branch.LRO module (--lro_ckpt)
BKM = [None]   # [B, n] bool block identifier mask of the current batch (--branch_restrict), set by run_batch_vwb


def step(model, toks, pkv, dev):
    FT.CTX["li"] = 0
    FT.CTX["lli"] = 0
    out = model(toks.view(-1, 1).to(dev), past_key_values=pkv, use_cache=True)
    return out.logits[:, -1].float(), out.past_key_values


def _n_heads(model):
    c = model.config
    return getattr(c, "num_heads", None) or getattr(c, "num_attention_heads")


def run_batch_vwb(model, tok, batch, args, L, dev, stop, Lb=None):
    """P1 (modes vwb / ls): one stream; while the first identifier is generated the chosen layers' outputs get the
    read-only correction of fla_torch._vwb from the cached (k, v) of the block's identifier tokens."""
    B, pad = len(batch), tok.eos_token_id
    ns = [len(it["ids"]) for it in batch]
    P = args.max_cache
    pos = torch.zeros(B, P, dtype=torch.long); pm = torch.zeros(B, P)
    for b, it in enumerate(batch):
        ip = it["ident_pos"][-P:]
        pos[b, : len(ip)] = torch.tensor(ip, dtype=torch.long); pm[b, : len(ip)] = 1
    if getattr(args, "branch_restrict", False) or getattr(args, "lro_ckpt", ""):
        nmax = max(len(it["ids"]) for it in batch)
        bk = torch.zeros(B, nmax, dtype=torch.bool)
        for b, it in enumerate(batch):
            bk[b, it["bkm_pos"]] = True
        BKM[0] = bk
    layers = [int(x) for x in args.layers.split(",")]
    cfg = {"layers": set(layers), "pos": pos.to(dev), "pmask": pm.to(dev),
           "mode": args.mode, "tau": args.tau, "lam": args.lam, "m": args.m, "on": torch.zeros(B, device=dev),
           "c": getattr(args, "c", 1.0), "gate_rate": getattr(args, "gate_rate", 0.0),
           "zgate": getattr(args, "zgate", 0.0), "dump": {} if getattr(args, "dump", False) else None,
           "no_readout": getattr(args, "no_readout", False)}
    if args.mode in ("vwbb", "glaa", "glac", "attn", "attng", "ksr"):
        # cache size per (layer, head) proportional to the gold-free block readout share (run_gate), same total budget
        if args.budget == "uniform":     # no share file needed; only valid when the gate cannot fire (tau > 1)
            sh = torch.ones(B, len(layers), _n_heads(model))
        else:
            sh = torch.stack([it["share"] for it in batch]).float()[:, layers]       # [B, nL, H]
        if args.budget == "random":
            # control: the same per-item budget values, assigned to (layer, head) in a random order (seeded by id)
            for b, it in enumerate(batch):
                g = torch.Generator().manual_seed(int(hashlib.md5(it["id"].encode()).hexdigest(), 16) % 2 ** 31)
                flat = sh[b].reshape(-1)
                sh[b] = flat[torch.randperm(flat.numel(), generator=g)].reshape(sh[b].shape)
        sh = sh / sh.sum((1, 2), keepdim=True).clamp_min(1e-9)
        tot = args.m * len(layers) * sh.shape[-1]
        mb = (sh * tot).round().long()
        cfg["mbudget"] = {l: mb[:, j] for j, l in enumerate(layers)}
    with torch.no_grad():
        if args.fake_name:
            # diagnostic (uses the gold name): the cache comes from a prefill of the prompt with the target name
            # renamed inside the cross-file block; the decoded stream is the unchanged prompt
            fpos = torch.zeros(B, P, dtype=torch.long); fpm = torch.zeros(B, P)
            for b, it in enumerate(batch):
                ip = it["fake_ident_pos"][-P:]
                fpos[b, : len(ip)] = torch.tensor(ip, dtype=torch.long); fpm[b, : len(ip)] = 1
            cfg.update(pos=fpos.to(dev), pmask=fpm.to(dev))
            prefill(model, [it["fake_ids"] for it in batch], [len(it["fake_ids"]) - 1 for it in batch], L, pad, dev,
                    extra={"vwb": cfg, "li": 0})
            _sync()
            cfg["freeze"] = True
        if args.mode == "ksr":   # state right after the cross-file block, per key layer
            cfg["capture_blk"] = True
            prefill(model, [it["ids"] for it in batch], [it["cb"] for it in batch], L, pad, dev, extra={"vwb": cfg, "li": 0})
            _sync()
            cfg["capture_blk"] = False
        _, pkv = prefill(model, [it["ids"] for it in batch], [n - 1 for n in ns], L, pad, dev,
                         extra={"vwb": cfg, "li": 0})
        FT.CTX.update(vwb=cfg)
        kv_main = FT.CTX.get("kv")
        last = torch.tensor([it["ids"][-1] for it in batch])
        FT.CTX["positions"] = torch.tensor(ns, device=dev)[:, None] - 1
        cfg["on"] = torch.ones(B, device=dev)
        lp, pkv = step(model, last, pkv, dev)
        _sync()
        cad = getattr(args, "alpha", 0.0) > 0 and not getattr(args, "forced_line", False)
        # gated CAD: the contrast only for items whose read-out gate passed an entry at the first decode step
        fired0 = cfg.get("fired")
        cadm = ((fired0 > 0).cpu().tolist() if torch.is_tensor(fired0) else [False] * B) \
            if getattr(args, "cad_gate", False) else [True] * B
        if cad:
            # P1 + CAD: name-only contrast with the in-file-only prompt (as run_batch's cad); the contrast stream runs
            # without the P1 correction (on = 0 while it steps)
            nb = [len(it["b_ids"]) for it in batch]
            lg, cadkv = prefill(model, [it["b_ids"] for it in batch], nb, Lb, pad, dev)
            kv_cad = FT.CTX.get("kv")
            lb = lg.float().gather(1, (torch.tensor(nb, device=dev) - 1)[:, None, None].expand(-1, 1, lg.shape[-1]))[:, 0]
            del lg
            FT.CTX["vwb"] = cfg
            _sync()
        new = [[] for _ in range(B)]
        done = [False] * B
        if getattr(args, "forced", False) or getattr(args, "forced_line", False):
            # teacher-forced: predict each name token from the gold prefix, correction on throughout (the forced text
            # is an identifier, so the generation rule would keep it on); new[b] = argmax at each of len(gold)+1 steps
            G = max(len(it["gold"]) for it in batch)
            line = getattr(args, "forced_line", False)
            NLL = [[] for _ in range(B)]; FIRED = [[] for _ in range(B)]
            prev_fired = torch.zeros(B)
            for s in range(G + 1):
                if cad:   # teacher-forced CAD (as Sol's rb_fix.py): contrast at every name position
                    pr = ((1 + args.alpha) * torch.log_softmax(lp.float(), -1)
                          - args.alpha * torch.log_softmax(lb.float(), -1)).argmax(-1).cpu().tolist()
                    pp = lp.argmax(-1).cpu().tolist()
                    pr = [pr[b] if cadm[b] else pp[b] for b in range(B)]
                else:
                    pr = lp.argmax(-1).cpu().tolist()
                if line:   # per-token NLL of the gold token and whether any key layer's gate fired at this step
                    gl = torch.tensor([batch[b]["gold"][s] if s < len(batch[b]["gold"]) else 0 for b in range(B)])
                    nll = (-torch.log_softmax(lp.float(), -1).gather(1, gl.to(lp.device)[:, None])[:, 0]).cpu().tolist()
                    fc = cfg.get("fired"); fc = fc.cpu() if torch.is_tensor(fc) else torch.zeros(B)
                    for b in range(B):
                        if s < len(batch[b]["gold"]):
                            NLL[b].append(nll[b]); FIRED[b].append(int(fc[b] > prev_fired[b]))
                    prev_fired = fc.clone()
                for b in range(B):
                    if s <= len(batch[b]["gold"]):
                        new[b].append(pr[b])
                if s == G:
                    break
                toks = [batch[b]["gold"][s] if s < len(batch[b]["gold"]) else pad for b in range(B)]
                if line and getattr(args, "on_rule", "first") == "first":
                    on = [s < len(batch[b]["gold"]) and bool(re.fullmatch(
                        r"\s*\w*", tok.decode(batch[b]["gold"][: s + 1], skip_special_tokens=True))) for b in range(B)]
                else:
                    on = [s < len(batch[b]["gold"]) for b in range(B)]
                cfg["on"] = torch.tensor([float(x) for x in on], device=dev)
                FT.CTX["positions"] = (torch.tensor(ns, device=dev) + s)[:, None]
                if cad:
                    FT.CTX["kv"] = kv_main
                lp, pkv = step(model, torch.tensor(toks), pkv, dev)
                if cad:
                    on_main = cfg["on"]
                    cfg["on"] = torch.zeros(B, device=dev)
                    FT.CTX["kv"] = kv_cad
                    FT.CTX["positions"] = (torch.tensor(nb, device=dev) + s)[:, None]
                    lb, cadkv = step(model, torch.tensor(toks), cadkv, dev)
                    cfg["on"] = on_main
                _sync()
            done = [True] * B
            if line:
                LAST_LINE[:] = [{"nll": NLL[b], "fired": FIRED[b]} for b in range(B)]
        for s in range(0 if all(done) else 50):
            if cad:
                name_live = [not new[b] or bool(re.fullmatch(r"\s*\w*", tok.decode(new[b], skip_special_tokens=True)))
                             for b in range(B)]
                sc = (1 + args.alpha) * torch.log_softmax(lp, -1) - args.alpha * torch.log_softmax(lb, -1)
                t_fix, t_plain = sc.argmax(-1).cpu().tolist(), lp.argmax(-1).cpu().tolist()
                toks = [t_fix[b] if (name_live[b] and cadm[b]) else t_plain[b] for b in range(B)]
            else:
                toks = lp.argmax(-1).cpu().tolist()
            for b in range(B):
                if not done[b]:
                    new[b].append(toks[b])
                    if toks[b] == pad or stop(new[b]) or s == 49:
                        done[b] = True
            if all(done):
                break
            in_name = [(getattr(args, "on_rule", "first") == "all" or
                        bool(re.fullmatch(r"\s*\w*", tok.decode(new[b], skip_special_tokens=True)))) and not done[b]
                       for b in range(B)]
            cfg["on"] = torch.tensor([float(x) for x in in_name], device=dev)
            FT.CTX["positions"] = (torch.tensor(ns, device=dev) + s)[:, None]
            if cad:
                FT.CTX["kv"] = kv_main
            lp, pkv = step(model, torch.tensor(toks), pkv, dev)
            if cad and any(in_name):
                on_main = cfg["on"]
                cfg["on"] = torch.zeros(B, device=dev)
                FT.CTX["kv"] = kv_cad
                FT.CTX["positions"] = (torch.tensor(nb, device=dev) + s)[:, None]
                lb, cadkv = step(model, torch.tensor(toks), cadkv, dev)
                cfg["on"] = on_main
            _sync()
    LAST_CFG[:] = [cfg]       # diagnostics (diag_rb_vs_cc.py): selected cache entries per layer
    fired = cfg.get("fired"); on_steps = cfg.get("on_steps")
    LAST_STATS[:] = [{"vwb_fired": float(fired[b]) if fired is not None else 0.0, "cad_on": bool(cadm[b]) if cad else False,
                      "vwb_on": float(on_steps[b]) if on_steps is not None else 0.0} for b in range(B)] \
        if fired is not None else [{} for _ in range(B)]
    FT.CTX.clear()
    return new


LAST_CFG = []     # the P1 config of the last vwb batch (cache, selections), for CPU diagnostics
LAST_LINE = []    # per item of the last forced-line batch: per-token NLL of the gold line and gate firing
LAST_STATS = []   # per item of the last vwb batch: layer-steps with a gated write / layer-steps with the fix on


def run_batch(model, tok, batch, args, L, Lb, dev, stop):
    """batch: list of dicts with ids (prompt), cb (tokens up to the end of the cross-file block), b_ids."""
    if args.mode in ("vwb", "vwbb", "vwbn", "ls", "glaa", "glac", "attn", "attng", "ksr"):
        return run_batch_vwb(model, tok, batch, args, L, dev, stop, Lb)
    B, pad = len(batch), tok.eos_token_id
    ns = [len(it["ids"]) for it in batch]
    layers = [int(x) for x in args.layers.split(",")] if args.layers else []
    refresh = args.mode in ("refresh", "combo")
    cad = args.mode in ("cad", "combo")
    with torch.no_grad():
        LAST_STATS.clear()
        S_blk = {}
        if refresh:
            _, pkv_b = prefill(model, [it["ids"] for it in batch], [it["cb"] for it in batch], L, pad, dev)
            S_blk = {i: pkv_b.layers[i].state["recurrent_state"].clone() for i in layers}
            del pkv_b
            _sync()
        _, plain = prefill(model, [it["ids"] for it in batch], [n - 1 for n in ns], L, pad, dev)
        kv_plain = FT.CTX.get("kv")      # attention layers keep their KV in CTX["kv"]: one dict per stream
        last = torch.tensor([it["ids"][-1] for it in batch])
        main = None
        if refresh:
            main = copy.deepcopy(plain)
            for i in layers:
                S = main.layers[i].state["recurrent_state"]
                main.layers[i].state["recurrent_state"] = ((1 - args.beta) * S.float() + args.beta * S_blk[i].float()).to(S.dtype)
            FT.CTX["positions"] = torch.tensor(ns, device=dev)[:, None] - 1
            lm, main = step(model, last, main, dev)
        FT.CTX["positions"] = torch.tensor(ns, device=dev)[:, None] - 1
        lp, plain = step(model, last, plain, dev)
        lb = cadkv = None
        if cad:
            nb = [len(it["b_ids"]) for it in batch]
            lg, cadkv = prefill(model, [it["b_ids"] for it in batch], nb, Lb, pad, dev)
            kv_cad = FT.CTX.get("kv")
            lb = lg.float().gather(1, (torch.tensor(nb, device=dev) - 1)[:, None, None].expand(-1, 1, lg.shape[-1]))[:, 0]
        _sync()
        new = [[] for _ in range(B)]
        done = [False] * B
        for s in range(50):
            in_name = [not new[b] or bool(re.fullmatch(r"\s*\w*", tok.decode(new[b], skip_special_tokens=True)))
                       for b in range(B)]
            fix_live = any(in_name[b] and not done[b] for b in range(B))
            base = lm if (refresh and fix_live) else lp
            if cad and fix_live:
                sc = (1 + args.alpha) * torch.log_softmax(base, -1) - args.alpha * torch.log_softmax(lb, -1)
            else:
                sc = base
            t_fix = sc.argmax(-1).cpu().tolist()
            t_plain = lp.argmax(-1).cpu().tolist()
            toks = []
            for b in range(B):
                t = t_fix[b] if (in_name[b] and (refresh or cad)) else t_plain[b]
                toks.append(t)
                if not done[b]:
                    new[b].append(t)
                    if t == pad or stop(new[b]) or s == 49:
                        done[b] = True
            if all(done):
                break
            tt = torch.tensor(toks)
            FT.CTX["positions"] = (torch.tensor(ns, device=dev) + s)[:, None]
            FT.CTX["kv"] = kv_plain
            lp, plain = step(model, tt, plain, dev)
            if fix_live and refresh:
                lm, main = step(model, tt, main, dev)
            if fix_live and cad:
                FT.CTX["positions"] = (torch.tensor([len(it["b_ids"]) for it in batch], device=dev) + s)[:, None]
                FT.CTX["kv"] = kv_cad
                lb, cadkv = step(model, tt, cadkv, dev)
                lb = lb.float()
            _sync()
    FT.CTX.clear()
    return new


def worker(rank, args, items_path, out_dir):
    import torch_xla
    import torch_xla.runtime as xr
    if args.xla_cache:
        xr.initialize_cache(os.path.expanduser(args.xla_cache), readonly=xr.global_ordinal() != 0)
    rank, world = xr.global_ordinal(), xr.world_size()
    dev = torch_xla.device()
    data = torch.load(items_path, weights_only=False)
    mine = [it for k, it in enumerate(data["items"]) if k % world == rank]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).eval().to(dev)
    if getattr(args, "lro_ckpt", ""):
        import attn_branch
        st = torch.load(args.lro_ckpt, map_location="cpu")
        c_ = model.config
        kdim = getattr(c_, "head_dim", None) or int(c_.hidden_size * getattr(c_, "expand_k", 1)) // c_.num_heads
        rank = st["Uq"].shape[-1] if "Uq" in st else 0
        lro = attn_branch.LRO([int(x) for x in args.lro_layers.split(",")], c_.num_heads, kdim, rank)
        lro.load_state_dict(st)
        LRO_MOD[0] = lro.to(dev)
    if getattr(args, "lora_layers", ""):
        import attn_branch
        st = torch.load(args.branch_ckpt, map_location="cpu")
        ls_ = [int(x) for x in args.lora_layers.split(",")]
        r_ = st[f"{ls_[0]}.q_proj.A"].shape[0]
        mod, _ = attn_branch.attach_lora_layers(model, ls_, r_, st)
        mod.to(dev)
        for n, p in mod.named_parameters():
            if ".base." not in f".{n}":
                p.data = p.data.float()
    elif getattr(args, "branch_ckpt", ""):
        # trained attention branch / LoRA (train_branch.py) on a frozen layer; parameters kept in fp32 as in training
        import attn_branch
        mod, _ = attn_branch.attach(model, args.branch_layer, args.branch_kind,
                                    torch.load(args.branch_ckpt, map_location="cpu"),
                                    restrict=getattr(args, "branch_restrict", False))
        mod.to(dev)
        for n, p in mod.named_parameters():
            if ".base." not in f".{n}":
                p.data = p.data.float()
    stop = bench_eval.stop_fn_factory(tok, "cceval", tf_eval.comment_sym(args.lang))   # RepoBench items too: the rest of one line is generated
    buckets = [int(b) for b in args.buckets.split(",")]
    part = open(os.path.join(out_dir, f"part{rank}.jsonl"), "a")
    groups = {}
    for it in mine:
        key = (tf_eval.bucket_len(max(len(it["ids"]), len(it.get("fake_ids", ()))), buckets),
               tf_eval.bucket_len(len(it["b_ids"]), buckets))
        groups.setdefault(key, []).append(it)
    t0, k = time.time(), 0
    for (L, Lb) in sorted(groups):
        g = groups[(L, Lb)]
        for s0 in range(0, len(g), args.batch):
            chunk = g[s0:s0 + args.batch]
            padded = chunk + [chunk[0]] * (args.batch - len(chunk))
            outs = run_batch(model, tok, padded, args, L, Lb, dev, stop)
            stats = list(LAST_STATS) if args.mode in ("vwb", "vwbb", "vwbn", "ls", "glaa", "glac", "attn", "attng", "ksr") else []
            for j, (it, new) in enumerate(zip(chunk, outs)):
                full = tok.decode(it["ids"] + new, skip_special_tokens=True)
                pred = full[len(tok.decode(it["ids"], skip_special_tokens=True)):]
                row = {"_i": it["_i"], "id": it["id"], "gt": it["gt"], "pred": pred}
                if args.forced_line:
                    row = {"_i": it["_i"], "id": it["id"], **LAST_LINE[j]}
                elif args.forced:
                    from eval_controlled import continues_identifier
                    gold = it["gold"]
                    match = [p == g for p, g in zip(new[: len(gold)], gold)]
                    ended = not continues_identifier(tok.convert_ids_to_tokens(new[len(gold)]))
                    row = {"_i": it["_i"], "id": it["id"], "name_ntok": len(gold),
                           "prefix": all(match[1:]) and ended, "full": all(match) and ended}
                if "name" in it and args.bench != "cceval":
                    row["name"] = it["name"]
                if j < len(stats):
                    row.update(stats[j])
                if args.fake_name or getattr(args, "fake_prompt", False):
                    row["fake"] = it.get("fake")
                part.write(json.dumps(row) + "\n"); part.flush()
            k += len(chunk)
            if rank == 0:
                print(f"[rank0 {args.tag} {args.mode}] {k}/{len(mine)} {time.time() - t0:.0f}s", flush=True)
    part.close()
    try:   # device memory high-water mark (rank 0), for the cache-size sensitivity runs
        import torch_xla.core.xla_model as xm
        mi = xm.get_memory_info(dev)
        if rank == 0:
            print(f"[rank0 {args.tag} {args.mode}] memory {mi}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[rank{rank}] memory info unavailable: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["refresh", "cad", "combo", "vwb", "vwbb", "vwbn", "ls", "glaa", "glac", "attn", "attng", "ksr"], required=True)
    ap.add_argument("--tau", type=float, default=0.5, help="vwb: cosine threshold for using a cached write")
    ap.add_argument("--lam", type=float, default=1.0, help="ls: ridge term")
    ap.add_argument("--gate_rate", type=float, default=0.0,
                    help="vwb*: rate-calibrated gate, the fraction of budgeted entries that pass per head (0 = fixed tau)")
    ap.add_argument("--zgate", type=float, default=0.0,
                    help="vwb*: relative gate, an entry passes if cos >= mean + z * std over the item's budgeted entries "
                         "of that head (and cos >= tau; pass --tau -1 for no floor); 0 = off")
    ap.add_argument("--cad_gate", action="store_true",
                    help="vwb* with --alpha: name-only CAD only on items whose read-out gate fires at the first decode step")
    ap.add_argument("--no_readout", action="store_true",
                    help="vwb*: compute the gate (firing stats, --cad_gate) but do not add the read-out correction")
    ap.add_argument("--branch_ckpt", default="", help="train_branch.py checkpoint to attach before evaluation")
    ap.add_argument("--branch_layer", type=int, default=17)
    ap.add_argument("--branch_kind", default="branch", choices=["branch", "lora"])
    ap.add_argument("--lro_ckpt", default="", help="v3 learned read-out checkpoint (train_branch --kind lro)")
    ap.add_argument("--lro_layers", default="10,17,18,20,21")
    ap.add_argument("--lora_layers", default="", help="multi-layer LoRA checkpoint (--branch_ckpt) on these layers")
    ap.add_argument("--fake_prompt", action="store_true", help="diagnostic: rename the gold name inside the block of the decoded prompt")
    ap.add_argument("--branch_restrict", action="store_true", help="v2 branch: keys only at block identifier tokens")
    ap.add_argument("--c", type=float, default=1.0, help="glaa / glac / attn / attng: scale of the added read-out")
    ap.add_argument("--m", type=int, default=64, help="vwb / ls: cached writes kept per head (largest residuals)")
    ap.add_argument("--max_cache", type=int, default=256, help="vwb / ls: block identifier tokens cached (last ones)")
    ap.add_argument("--budget", default="readout", choices=["readout", "random", "uniform"],
                    help="vwbb: per-(layer, head) cache budget from the readout share, or the same values shuffled")
    ap.add_argument("--fake_name", action="store_true",
                    help="vwb*: diagnostic control (uses the gold name) - cache from the prompt with the target name "
                         "renamed in the cross-file block")
    ap.add_argument("--bench", default="cceval", choices=["cceval", "rbxfile", "rbimport", "xnames", "xnames_noctx", "rbxjava"],
                    help="rbxfile / rbimport: RepoBench items of rbxfile.py (prompt includes the gold line prefix)")
    ap.add_argument("--lang", default="python", choices=["python", "java", "lca"],
                    help="CrossCodeEval language (java: '//' comments, Java keywords excluded from the cache; "
                         "lca: Long Code Arena in the CrossCodeEval format, Python, build_lca_cceval.py)")
    ap.add_argument("--forced_line", action="store_true",
                    help="vwb*: teacher-forced through the whole gold completion line; rows get per-token nll and fired")
    ap.add_argument("--on_rule", default="first", choices=["first", "all"],
                    help="vwb*: correction on during the first identifier (default) or at every token (stress test)")
    ap.add_argument("--swap_block", action="store_true",
                    help="irrelevant-snippet test: the cross-file block replaced by the block of an item from another "
                         "repo with the closest token length (ties by a seeded draw)")
    ap.add_argument("--forced", action="store_true",
                    help="vwb*: teacher-forced through the gold name (correction on), rows get prefix / full")
    ap.add_argument("--layers", default="")
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--only_ids", default="")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--buckets", default="512,1024,1536,2048")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--xla_cache", default="")
    args = ap.parse_args()
    tf_eval.env_paths(args.lang)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = JAVA_KW if args.lang == "java" or args.bench == "rbxjava" else KW
    only = {l.strip() for l in open(args.only_ids)} if args.only_ids else None
    out_dir = os.path.join(os.environ.get("RESULTS", os.path.join(HERE, "..", "results_tpu")), "bench_fix")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{args.tag}_{args.mode}{args.suffix}.jsonl")
    work = out + ".work"
    os.makedirs(work, exist_ok=True)
    done = set()
    for f in [out] + [os.path.join(work, x) for x in os.listdir(work) if x.endswith(".jsonl")]:
        if os.path.exists(f):
            for l in open(f):
                try:
                    done.add(json.loads(l)["id"])
                except json.JSONDecodeError:
                    continue
    share = None
    if args.budget == "uniform" and args.tau <= 1:
        raise SystemExit("--budget uniform is only for same-path plain / CAD runs with tau > 1 (gate never fires)")
    if args.mode in ("vwbb", "glaa", "glac", "attn", "attng", "ksr") and args.budget != "uniform":
        share = torch.load(os.path.join(os.environ.get("RESULTS", os.path.join(HERE, "..", "results_tpu")), "gate",
                                        f"{args.tag}{'' if args.bench == 'cceval' else '_' + args.bench}{'' if args.lang == 'python' else '_' + args.lang}.pt"))
    items = []
    if args.bench == "cceval":
        src = bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25", comment=tf_eval.comment_sym(args.lang))
    elif args.bench == "rbxjava":
        import rbxfile_java
        src = rbxfile_java.items(tok, ("cross_file_first", "cross_file_random"))
    elif args.bench.startswith("xnames"):
        import xfile_names
        src = xfile_names.items(tok, noctx=args.bench == "xnames_noctx")
    else:
        import rbxfile
        src = rbxfile.items(tok, args.bench[2:])
    if args.swap_block:
        src = list(src)
        repo = {}
        for l in open(f"{bench_eval.CCEVAL}/line_completion_rg1_bm25.jsonl"):
            r = json.loads(l); repo[r["metadata"]["task_id"]] = r["metadata"]["repository"]
        blocks = [(it["id"], it["text"][:it["ctx_len"]], len(tok(it["text"][:it["ctx_len"]]).input_ids))
                  for it in src if it["ctx_len"] > 0]
        swapped = []
        for it in src:
            if it["ctx_len"] == 0:
                swapped.append(it); continue
            n0 = len(tok(it["text"][:it["ctx_len"]]).input_ids)
            cand = [(abs(n - n0), int(hashlib.md5((it["id"] + "|" + j).encode()).hexdigest(), 16), blk)
                    for j, blk, n in blocks if repo[j] != repo[it["id"]]]
            blk = min(cand)[2]
            swapped.append(dict(it, text=blk + it["text"][it["ctx_len"]:], ctx_len=len(blk)))
        src = swapped
    for it in src:
        if it["ctx_len"] == 0 or (only and it["id"] not in only) or it["id"] in done:
            continue
        if getattr(args, "fake_prompt", False):
            # DIAGNOSTIC (uses the gold name): the name is renamed (rot13) inside the cross-file block of the prompt
            # that is decoded; does the fix pull the first identifier toward the fake name?
            fk = _fake(it["name"])
            blk = word_re(it["name"]).sub(fk, it["text"][:it["ctx_len"]])
            it = dict(it, text=blk + it["text"][it["ctx_len"]:], ctx_len=len(blk), fake=fk)
        enc = tok(it["text"], return_offsets_mapping=True)
        cb = next((j for j, (a, b) in enumerate(enc.offset_mapping) if a >= it["ctx_len"] and j > 0), None)
        if cb is None or not cb < len(enc.input_ids) - 1:
            continue
        pieces = tok.convert_ids_to_tokens(enc.input_ids[:cb])
        ident_pos = [j for j, p_ in enumerate(pieces) if re.fullmatch(r"[A-Za-z_]\w*", p_.replace("\u2581", ""))
                     and p_.replace("\u2581", "") not in kw]                      # identifier tokens of the block
        if getattr(args, "branch_restrict", False) or getattr(args, "lro_ckpt", ""):
            import build_train_masks
            bkm_pos = [int(j) for j in build_train_masks.block_mask(pieces, cb, kw).nonzero()[0]]
        else:
            bkm_pos = []
        items.append({"_i": len(items), "id": it["id"], "gt": it["gt"], "ids": enc.input_ids, "cb": cb, "bkm_pos": bkm_pos,
                      "fake": it.get("fake"),
                      "b_ids": tok(it.get("b_text", it["text"][it["ctx_len"]:])).input_ids, "ident_pos": ident_pos})
        if args.forced_line:
            # teacher-forced through the gold line: prompt = tokens of (prompt + gt) before the line, gold = the rest
            el = tok(it["text"] + it["gt"], return_offsets_mapping=True)
            fl = next((j for j, (a, b) in enumerate(el.offset_mapping) if b > len(it["text"])), None)
            if fl is None or fl < 2:
                items.pop(); continue
            items[-1].update(ids=el.input_ids[:fl], gold=el.input_ids[fl:])
        elif args.forced:
            # teacher-forced: prompt = the tokens before the name in (prompt + name); gold = the name's tokens
            items[-1].update(ids=it["ids"][:it["first"]], gold=it["ids"][it["first"]:])
        if args.bench != "cceval":
            items[-1]["name"] = it["name"]
        if args.fake_name:
            fake = _fake(it["name"])
            ftext = word_re(it["name"]).sub(fake, it["text"][:it["ctx_len"]]) + it["text"][it["ctx_len"]:]
            fenc = tok(ftext, return_offsets_mapping=True)
            fcl = it["ctx_len"] + len(ftext) - len(it["text"])
            fcb = next((j for j, (a, b) in enumerate(fenc.offset_mapping) if a >= fcl and j > 0), len(fenc.input_ids))
            fp = tok.convert_ids_to_tokens(fenc.input_ids[:fcb])
            items[-1].update(fake=fake if ftext != it["text"] else None, fake_ids=fenc.input_ids,
                             fake_ident_pos=[j for j, p_ in enumerate(fp) if re.fullmatch(r"[A-Za-z_]\w*",
                                             p_.replace("\u2581", "")) and p_.replace("\u2581", "") not in KW])
        if share is not None:
            if share.get(it["id"]) is None:
                items.pop(); continue
            items[-1]["share"] = share[it["id"]].float()
        if args.limit and len(items) >= args.limit:
            break
    print(f"[{args.tag} {args.mode}] {len(items)} items to run", flush=True)
    if items:
        tmp = os.path.join(work, "items.pt")
        torch.save({"items": items}, tmp)
        import torch_xla
        torch_xla.launch(worker, args=(args, tmp, work))
    rows = []
    for f in sorted(os.listdir(work)):
        if f.endswith(".jsonl"):
            for l in open(os.path.join(work, f)):
                try:
                    rows.append(json.loads(l))
                except json.JSONDecodeError:
                    pass
    rows.sort(key=lambda r: r.pop("_i"))
    with open(out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for f in os.listdir(work):
        os.remove(os.path.join(work, f))
    os.rmdir(work)
    print(f"[{args.tag} {args.mode}] wrote {len(rows)} rows to {out}", flush=True)


if __name__ == "__main__":
    main()
