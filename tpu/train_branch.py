"""Train the attention branch (or the parameter-matched LoRA control) on a frozen model, one TPU chip per run.
Loss: next-token cross-entropy on the in-file tokens only (mask from build_train_data.py). Only the new parameters train;
the backbone is frozen (no gradients are kept for it, and the layers below the branch run without a graph because no
tensor there requires grad). AdamW, linear warm-up then cosine, bf16 weights and activations, fp32 optimizer state.
Checkpoints (new parameters only) at the token counts in --save_at.
  # one chip:  TPU_VISIBLE_CHIPS=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_PORT=8476 \\
  python tpu/train_branch.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --layer 17 --kind branch \\
      --data ~/data/train_py/map --tokens 50000000 --save_at 10000000,25000000,50000000
  # CPU check (step-0 identity, a few steps):  PJRT_DEVICE=CPU python tpu/train_branch.py ... --cpu_check
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import attn_branch
import fla_torch as FT

R = os.environ.get("RESULTS", "results_tpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--kind", default="branch", choices=["branch", "lora", "lro"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokens", type=int, default=50_000_000)
    ap.add_argument("--save_at", default="10000000,25000000,50000000")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--L", type=int, default=2048)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step (batch is split; same tokens per step)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=256, help="last sequences kept out of training (held-out loss)")
    ap.add_argument("--cpu_check", action="store_true")
    ap.add_argument("--lora_layers", default="", help="LoRA control on several layers (with --lora_rank)")
    ap.add_argument("--lora_rank", type=int, default=0)
    ap.add_argument("--lro_rank", type=int, default=0, help="v3m: rank of the learned metric on q and k (0 = v3)")
    ap.add_argument("--lro_layers", default="10,17,18,20,21", help="v3: layers of the learned read-out")
    ap.add_argument("--copy_weight", type=float, default=1.0,
                    help="v2b: loss weight of copy targets ({data}.cw.npy: in-file identifier starts whose name is in the block and not earlier in the file)")
    ap.add_argument("--restrict", action="store_true", help="v2: branch reads only the block's identifier tokens (+ null key)")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    FT.patch_fla()
    from transformers import AutoModelForCausalLM
    if a.cpu_check:
        dev = torch.device("cpu"); dtype = torch.float32
    else:
        import torch_xla
        dev = torch_xla.device(); dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).eval().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    ids = np.load(os.path.expanduser(a.data) + ".ids.npy", mmap_mode="r")
    msk = np.load(os.path.expanduser(a.data) + ".mask.npy", mmap_mode="r")
    L = 256 if a.cpu_check else a.L
    B = 2 if a.cpu_check else a.batch
    n_train = len(ids) - a.holdout
    batch0 = torch.tensor(np.array(ids[:B, -L:]), dtype=torch.long).to(dev)
    if a.cpu_check:
        with torch.no_grad():
            base = model(batch0).logits.float()
    if a.kind == "lro":
        a.restrict = True
        cfg_ = model.config
        kdim = getattr(cfg_, "head_dim", None) or int(cfg_.hidden_size * getattr(cfg_, "expand_k", 1)) // cfg_.num_heads
        mod = attn_branch.LRO([int(x) for x in a.lro_layers.split(",")], cfg_.num_heads, kdim, a.lro_rank).to(dev)
        params = list(mod.parameters())
    elif a.kind == "lora" and a.lora_layers:
        mod, params = attn_branch.attach_lora_layers(model, [int(x) for x in a.lora_layers.split(",")], a.lora_rank)
    else:
        mod, params = attn_branch.attach(model, a.layer, a.kind, restrict=a.restrict)
    bkm = np.load(os.path.expanduser(a.data) + ".bkm.npy", mmap_mode="r") if a.restrict else None
    cwm = np.load(os.path.expanduser(a.data) + ".cw.npy", mmap_mode="r") if a.copy_weight != 1.0 else None
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    n_par = sum(p.numel() for p in params)
    if a.cpu_check:
        if bkm is not None:
            FT.CTX["bkm"] = torch.tensor(np.array(bkm[:B, -L:]), dtype=torch.bool)
        if a.kind == "lro":
            FT.CTX["lro"] = mod.ctx()
        with torch.no_grad():
            new = model(batch0).logits.float()
        print(f"step-0 identity: max |logit diff| = {float((new - base).abs().max()):.3e}  (trainable params {n_par})", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    steps = a.tokens // (B * a.L)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps))))
    save_at = sorted(int(x) for x in a.save_at.split(",")) if a.save_at else []
    name = a.name or f"{a.tag}_{a.kind}_L{a.layer}_s{a.seed}"
    out_dir = os.path.join(R, "branch_ckpt", name)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(n_train)
    log = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    t0, seen = time.time(), 0
    for s in range(steps):
        sel = np.sort(order[(s * B) % n_train: (s * B) % n_train + B])
        x_all = torch.tensor(np.array(ids[sel, -L:]), dtype=torch.long)
        m_all = torch.tensor(np.array(msk[sel, -L:]), dtype=torch.float32)
        k_all = torch.tensor(np.array(bkm[sel, -L:]), dtype=torch.bool) if bkm is not None else None
        if cwm is not None:
            m_all = m_all + (a.copy_weight - 1.0) * torch.tensor(np.array(cwm[sel, -L:]), dtype=torch.float32)
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(s)
        opt.zero_grad(set_to_none=True)
        wsum = m_all[:, 1:].sum().clamp_min(1).to(dev)
        mb = B // a.accum
        tot = 0.0
        for j in range(a.accum):
            x = x_all[j * mb:(j + 1) * mb].to(dev); m = m_all[j * mb:(j + 1) * mb].to(dev)
            FT.CTX.clear()
            if k_all is not None:
                FT.CTX["bkm"] = k_all[j * mb:(j + 1) * mb].to(dev)
            if a.kind == "lro":
                FT.CTX["lro"] = mod.ctx()
            logits = model(x).logits
            lp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, x[:, 1:, None])[..., 0]
            part = -(lp * m[:, 1:]).sum() / wsum
            part.backward()
            tot = tot + part.detach()
            if a.accum > 1 and not a.cpu_check:   # cut the graph per micro-batch, or XLA keeps both alive at once
                import torch_xla
                torch_xla.sync()
        loss = tot
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if not a.cpu_check:
            import torch_xla
            torch_xla.sync()
        seen += B * a.L
        if s % 20 == 0 or s == steps - 1:
            lv = float(loss.detach().cpu())
            el = time.time() - t0
            rec = {"step": s, "tokens": seen, "loss": lv, "tok_per_s": seen / el, "elapsed_s": el, "lr": a.lr * sched(s)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
            if not math.isfinite(lv):
                raise SystemExit("non-finite loss")
        for t in list(save_at):
            if seen >= t:
                torch.save({k: v.detach().cpu() for k, v in mod.state_dict().items()},
                           os.path.join(out_dir, f"ckpt_{t // 1_000_000}M.pt"))
                save_at.remove(t)
    for t in list(save_at):   # targets the step grid ended just short of (steps * B * L < t): save the final state
        torch.save({k: v.detach().cpu() for k, v in mod.state_dict().items()},
                   os.path.join(out_dir, f"ckpt_{t // 1_000_000}M.pt"))
    json.dump({"model": a.model, "layer": a.layer, "kind": a.kind, "restrict": a.restrict, "copy_weight": a.copy_weight, "lro_layers": a.lro_layers, "lro_rank": a.lro_rank, "lora_layers": a.lora_layers, "lora_rank": a.lora_rank, "params": n_par, "steps": steps, "batch": B, "L": a.L,
               "lr": a.lr, "seed": a.seed, "data": a.data, "tokens": seen},
              open(os.path.join(out_dir, "config.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
