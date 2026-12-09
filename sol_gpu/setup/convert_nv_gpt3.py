"""Convert nvidia/gpt3-8b-multi-3.5t-base (Megatron-core checkpoint) to HF NemotronForCausalLM safetensors.

Architecture (from the checkpoint args): 32 layers, hidden 4096, 32 heads x 128 (plain MHA), FFN 16384 with squared
ReLU (no gate), LayerNorm with the "+1" weight convention and bias, RoPE on half of each head (rotary_percent 0.5),
no linear biases, untied embeddings, vocab 256000. HF Nemotron implements exactly this (LayerNorm1P, relu2,
partial_rotary_factor). Megatron packs q/k/v per head as [q_h, k_h, v_h]; we split them per head.
The tokenizer files are copied from ib-ssm/mamba2-8b-3t-4k-hf (same SentencePiece model, shared by the three
NVIDIA models).
Usage: python convert_nv_gpt3.py <megatron .pt> <out dir>
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.expanduser("~") + "/project/lib")
from inspect_megatron import P  # stub unpickler (no Megatron needed)  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
ck = torch.load(src, map_location="cpu", pickle_module=P, weights_only=False, mmap=True)
a = vars(ck["args"])
m = ck["model"]
L, H, NH = a["num_layers"], a["hidden_size"], a["num_attention_heads"]
D = a["kv_channels"]
assert not a.get("group_query_attention") and not a.get("swiglu") and a.get("squared_relu") and a.get("apply_layernorm_1p")

sd = {"model.embed_tokens.weight": m["embedding.word_embeddings.weight"],
      "model.norm.weight": m["decoder.final_layernorm.weight"], "model.norm.bias": m["decoder.final_layernorm.bias"],
      "lm_head.weight": m["output_layer.weight"]}
for i in range(L):
    p, q = f"decoder.layers.{i}.", f"model.layers.{i}."
    sd[q + "input_layernorm.weight"] = m[p + "input_layernorm.weight"]
    sd[q + "input_layernorm.bias"] = m[p + "input_layernorm.bias"]
    sd[q + "post_attention_layernorm.weight"] = m[p + "pre_mlp_layernorm.weight"]
    sd[q + "post_attention_layernorm.bias"] = m[p + "pre_mlp_layernorm.bias"]
    qkv = m[p + "self_attention.linear_qkv.weight"].view(NH, 3 * D, H)
    sd[q + "self_attn.q_proj.weight"] = qkv[:, :D].reshape(NH * D, H)
    sd[q + "self_attn.k_proj.weight"] = qkv[:, D:2 * D].reshape(NH * D, H)
    sd[q + "self_attn.v_proj.weight"] = qkv[:, 2 * D:].reshape(NH * D, H)
    sd[q + "self_attn.o_proj.weight"] = m[p + "self_attention.linear_proj.weight"]
    sd[q + "mlp.up_proj.weight"] = m[p + "mlp.linear_fc1.weight"]
    sd[q + "mlp.down_proj.weight"] = m[p + "mlp.linear_fc2.weight"]
sd = {k: v.contiguous().to(torch.bfloat16) for k, v in sd.items()}

# shards of ~5 GB
shards, cur, size, idx = [], {}, 0, {}
for k, v in sd.items():
    cur[k] = v; size += v.numel() * 2
    if size > 5e9:
        shards.append(cur); cur, size = {}, 0
if cur:
    shards.append(cur)
for n, sh in enumerate(shards):
    name = f"model-{n+1:05d}-of-{len(shards):05d}.safetensors"
    save_file(sh, os.path.join(out, name), metadata={"format": "pt"})
    for k in sh:
        idx[k] = name
json.dump({"metadata": {"total_size": sum(v.numel() * 2 for v in sd.values())}, "weight_map": idx},
          open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)

cfg = {"architectures": ["NemotronForCausalLM"], "model_type": "nemotron", "vocab_size": a["padded_vocab_size"],
       "hidden_size": H, "intermediate_size": a["ffn_hidden_size"], "num_hidden_layers": L,
       "num_attention_heads": NH, "num_key_value_heads": NH, "head_dim": D, "hidden_act": "relu2",
       "max_position_embeddings": a["max_position_embeddings"], "partial_rotary_factor": a["rotary_percent"],
       "rope_theta": float(a.get("rotary_base", 10000)), "norm_eps": float(a.get("layernorm_epsilon", 1e-5)),
       "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False,
       "bos_token_id": 2, "eos_token_id": 3, "torch_dtype": "bfloat16"}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
tokdir = os.environ.get("NV_TOKDIR") or \
    [os.path.join(r, "") for r, d, f in os.walk(os.path.expandvars("/scratch/$USER") + "/hf_cache/hub/models--ib-ssm--mamba2-8b-3t-4k-hf/snapshots")][1]
for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
    shutil.copy(os.path.realpath(os.path.join(tokdir, f)), os.path.join(out, f))
print("wrote", out, len(sd), "tensors; rotary_base", a.get("rotary_base"), "eps", a.get("layernorm_epsilon"))
