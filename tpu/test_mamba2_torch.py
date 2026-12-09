"""mamba2_torch vs transformers' Mamba2Mixer.torch_forward (+ lib/mamba2_patch group-wise norm), CPU fp32, small random
config with the 8B layout (n_groups > 1, head_dim 64): full prefill, state carry-over through static decoding
(padded prefill + single-token steps), and the token-by-token recurrence.

  PJRT_DEVICE=CPU python tpu/test_mamba2_torch.py
"""
import sys
import types

import torch

import fla_torch as FT
import mamba2_torch as M2

fails = []


def check(name, a, b, tol=1e-4):
    err = (a.float() - b.float()).abs().max().item()
    ok = err <= tol * max(1.0, b.float().abs().max().item())
    print(f"{'ok  ' if ok else 'FAIL'} {name}: max abs diff {err:.2e} (|ref| max {b.float().abs().max().item():.2f})")
    if not ok:
        fails.append(name)


def main():
    from transformers import Mamba2Config
    from transformers.models.mamba2 import modeling_mamba2 as mm
    import mamba2_patch
    torch.manual_seed(0)
    cfg = Mamba2Config(hidden_size=256, num_heads=16, head_dim=32, n_groups=4, state_size=24, expand=2, conv_kernel=4,
                       use_conv_bias=True, use_bias=False, chunk_size=32, layer_norm_epsilon=1e-5, num_hidden_layers=1,
                       vocab_size=100)
    mix = mm.Mamba2Mixer(cfg, 0).eval()
    with torch.no_grad():
        for p in mix.parameters():
            p.normal_(0, 0.2)
        mix.A_log.copy_(torch.rand(16).mul(2).log1p())
        mix.dt_bias.copy_(torch.randn(16) * 0.5 - 1)
    mamba2_patch.apply(types.SimpleNamespace(modules=mix.modules, config=cfg))
    x = torch.randn(1, 150, 256)
    with torch.no_grad():
        ref = mix.torch_forward(x)                                      # HF reference (prefill, no cache)
        out = M2.mixer_forward(mix, x)
        check("prefill 150 tokens vs HF torch_forward", out, ref)
        # static decoding: prefill 100 real tokens padded to 128, then 50 single steps, vs one pass over 150
        FT.CTX.clear(); FT.CTX.update(valid_len=torch.tensor([100]), ssm={})
        xp = torch.cat([x[:, :100], torch.randn(1, 28, 256)], 1)
        o1 = M2.mixer_forward(mix, xp)[:, :100]
        FT.CTX.pop("valid_len")
        steps = [M2.mixer_forward(mix, x[:, t:t + 1]) for t in range(100, 150)]
        FT.CTX.clear()
        check("padded prefill 100 (+28 pad) + 50 steps vs one pass", torch.cat([o1] + steps, 1), ref)
        # HF's own cached decoding path as a second reference for the step semantics
        cache = mm.Mamba2Cache(cfg, 1, dtype=torch.float32, device="cpu")
        a = mix.torch_forward(x[:, :100], cache_params=cache, cache_position=torch.arange(100))
        bs = [mix.torch_forward(x[:, t:t + 1], cache_params=cache, cache_position=torch.tensor([t])) for t in range(100, 150)]
        check("HF cached decode agrees with HF prefill (sanity of the reference)", torch.cat([a] + bs, 1), ref)
    print("FAILED:", fails if fails else "none")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
