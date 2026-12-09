"""Side-differences table: what differs between the checkpoints besides the sequence-mixing layer.

Everything is read from the configs and from a model built on the meta device (no weights loaded):
parameter count, embedding tying, position encoding, short conv, recurrent state size, attention-layer positions.
Writes sol_gpu/results/benchmarks/model_facts.md.
"""
import os

import json

import torch
from transformers import AutoConfig, AutoModelForCausalLM

import fla  # noqa: F401

MODELS = [
    ("Transformer", "m-a-p/transformer_1.3B_baseline"),
    ("GLA", "m-a-p/1.3B-100B-GLA-pure"),
    ("DeltaNet", "m-a-p/1.3B-100B-DeltaNet-pure"),
    ("GDN", "m-a-p/1.3B-100B-GatedDeltaNet-pure"),
    ("GDN hybrid 3:1", "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1"),
    ("GDN hybrid 12:1", "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1"),
    ("Granite 1B dense", "ibm-granite/granite-4.0-1b-base"),
    ("Granite 1B hybrid", "ibm-granite/granite-4.0-h-1b-base"),
]


def describe(label, mid):
    cfg = AutoConfig.from_pretrained(mid)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    n_all = sum(p.numel() for p in model.parameters())
    emb = model.get_input_embeddings().weight.numel()
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    n_nonemb = n_all - emb - (0 if tied else model.get_output_embeddings().weight.numel())
    layers = model.model.layers
    attn_pos, lin_pos, conv, state = [], [], set(), set()
    for i, layer in enumerate(layers):
        mixer = getattr(layer, "attn", None) or getattr(layer, "self_attn", None) or getattr(layer, "mamba", None)
        if mixer is None:
            mixer = getattr(layer, "mixer", None)
        kind = type(mixer).__name__
        if kind == "Attention" or (kind.endswith("Attention") and "Linear" not in kind):  # softmax attention
            attn_pos.append(i)
            continue
        lin_pos.append(i)
        if getattr(mixer, "use_short_conv", False):
            conv.add(int(getattr(mixer, "conv_size", 0)))
        if hasattr(mixer, "conv_kernel_size"):
            conv.add(int(mixer.conv_kernel_size))
        if hasattr(mixer, "head_k_dim") and hasattr(mixer, "head_v_dim"):
            state.add(f"{mixer.num_heads}×{mixer.head_k_dim}×{mixer.head_v_dim}")
        elif hasattr(mixer, "ssm_state_size"):
            state.add(f"{mixer.num_heads}×{mixer.head_dim}×{mixer.ssm_state_size}")
    if attn_pos:
        if getattr(cfg, "position_embedding_type", "rope") == "nope":
            pos = "none (NoPE attention)"
        else:
            pos = f"RoPE (θ={getattr(cfg, 'rope_theta', None) or (cfg.attn or {}).get('rope_theta')}) in attention layers"
    else:
        pos = "none"
    return {
        "model": label, "id": mid, "params_total": n_all, "params_non_embedding": n_nonemb, "tied_embeddings": tied,
        "hidden": cfg.hidden_size, "layers": len(layers), "vocab": cfg.vocab_size,
        "attention_layers": attn_pos if len(attn_pos) < len(layers) else "all",
        "linear_or_ssm_layers": len(lin_pos), "short_conv_kernel": sorted(conv) or "-",
        "state_per_layer_heads×dk×dv": sorted(state) or "-", "position_encoding": pos,
        "mixer_type": sorted({type(getattr(l, 'attn', None) or getattr(l, 'mamba', None) or getattr(l, 'self_attn', None)).__name__ for l in layers}),
    }


def main():
    rows = []
    for label, mid in MODELS:
        try:
            rows.append(describe(label, mid))
        except Exception as e:  # e.g. Granite not downloaded yet
            rows.append({"model": label, "id": mid, "error": repr(e)[:200]})
        print(json.dumps(rows[-1]), flush=True)
    out = ["| model | params (non-emb) | tied emb | layers | attention layers | conv | state per linear layer | position |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            out.append(f"| {r['model']} | error: {r['error']} |||||||")
            continue
        out.append(f"| {r['model']} | {r['params_total']/1e9:.2f}B ({r['params_non_embedding']/1e9:.2f}B) | "
                   f"{'yes' if r['tied_embeddings'] else 'no'} | {r['layers']} (d={r['hidden']}) | {r['attention_layers'] if r['attention_layers'] else 'none'} | "
                   f"{r['short_conv_kernel']} | {', '.join(r['state_per_layer_heads×dk×dv']) if r['state_per_layer_heads×dk×dv'] != '-' else '-'} | {r['position_encoding']} |")
    open(os.path.expanduser("~") + "/project/sol_gpu/results/benchmarks/model_facts.md", "w").write("\n".join(out) + "\n")
    json.dump(rows, open(os.path.expanduser("~") + "/project/sol_gpu/results/benchmarks/model_facts.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
