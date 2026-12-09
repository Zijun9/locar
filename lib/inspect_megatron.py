"""List the tensors and args in a Megatron checkpoint without Megatron installed (stub unpickler, mmap)."""
import pickle, sys, torch

class Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): self.__dict__.update(s if isinstance(s, dict) else {"state": s})

class U(pickle.Unpickler):
    def find_class(self, mod, name):
        try:
            return super().find_class(mod, name)
        except Exception:
            return type(name, (Stub,), {})

class P:  # pickle_module shim
    Unpickler = U
    load = pickle.load
    __name__ = "pickle"

if __name__ == "__main__":
    ck = torch.load(sys.argv[1], map_location="cpu", pickle_module=P, weights_only=False, mmap=True)
    print(type(ck), list(ck.keys()) if isinstance(ck, dict) else "")
    args = ck.get("args")
    if args is not None:
        d = vars(args) if hasattr(args, "__dict__") else {}
        keys = ["num_layers", "hidden_size", "ffn_hidden_size", "num_attention_heads", "num_query_groups", "group_query_attention",
                "kv_channels", "seq_length", "max_position_embeddings", "position_embedding_type", "rotary_percent", "rotary_base",
                "normalization", "apply_layernorm_1p", "squared_relu", "swiglu", "untie_embeddings_and_output_weights",
                "padded_vocab_size", "add_bias_linear", "add_qkv_bias", "hybrid_override_pattern", "layernorm_epsilon",
                "mamba_state_dim", "mamba_head_dim", "mamba_num_groups", "tokenizer_type", "bf16", "fp16"]
        print({k: d.get(k) for k in keys if k in d})
    m = ck["model"]
    if "language_model" in m: m = m["language_model"]
    def walk(x, pre=""):
        if isinstance(x, dict):
            for k, v in x.items(): walk(v, pre + k + ".")
        elif torch.is_tensor(x):
            print(pre[:-1], tuple(x.shape), x.dtype)
    walk(m)
