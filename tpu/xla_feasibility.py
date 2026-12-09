"""Can the m-a-p 1.3B fla models run on TPU via torch_xla? Logits on XLA vs CPU fp32, plus timings.

First feasibility test (2026-11-06; results in feasibility_{transformer,gdn}.json, written with the earlier single-file
patch that became fla_torch.py). Usage (from ~/code-attn-analysis/tpu, txla venv):
    HF_HOME=~/hf HF_HUB_OFFLINE=1 PYTHONPATH=../lib/shims:. python xla_feasibility.py --model transformer
    ... --model gdn
    ... --unit           # only the chunked-delta-rule unit test (CPU)
"""
import argparse
import glob
import json
import os
import time

import torch

import fla_torch as FT

MODELS = {"transformer": "m-a-p/transformer_1.3B_baseline", "gdn": "m-a-p/1.3B-100B-GatedDeltaNet-pure"}
HERE = os.path.dirname(os.path.abspath(__file__))


def unit_test():
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
    torch.manual_seed(0)
    B, T, H, K, V = 1, 200, 2, 32, 48
    errs = {}
    # "random": independent keys; "correlated": near-identical keys, beta ~ 1, slow decay (the hard case for the
    # intra-chunk inverse, close to what trained GDN layers produce)
    for case in ("random", "correlated"):
        if case == "random":
            q, k = (FT.l2norm(torch.randn(B, T, H, K)) for _ in range(2))
            g, beta = -torch.rand(B, T, H) * 0.3, torch.rand(B, T, H)
        else:
            base = torch.randn(1, 1, H, K)
            q = FT.l2norm(torch.randn(B, T, H, K))
            k = FT.l2norm(base + 0.2 * torch.randn(B, T, H, K))
            g, beta = -torch.rand(B, T, H) * 0.01, 0.9 + 0.1 * torch.rand(B, T, H)
        v = torch.randn(B, T, H, V)
        ref, _ = naive_recurrent_gated_delta_rule(q, k, v, beta, g)
        out = FT.delta_rule(q, k, v, beta, g)[0]
        errs[case] = (out - ref).abs().max().item()
        print(f"unit [{case}]: chunked (block inverse) vs fla naive recurrent, max abs diff {errs[case]:.2e}"
              f" (|ref| max {ref.abs().max().item():.1f})")
    return errs


def prompt_ids(tok, n=1024):
    files = sorted(glob.glob(os.path.join(HERE, "..", "lib", "*.py")))
    text = "".join(open(f).read() for f in files)
    ids = tok(text).input_ids[:n]
    assert len(ids) == n
    return torch.tensor([ids])


def compare(ref, out, ids):
    ref, out = ref.float(), out.float()
    lp_ref, lp_out = ref.log_softmax(-1), out.log_softmax(-1)
    tgt = ids[0, 1:]
    nll = lambda lp: -lp[:-1].gather(-1, tgt[:, None]).mean().item()
    return {
        "max_abs_logit_diff": (ref - out).abs().max().item(),
        "mean_abs_logit_diff": (ref - out).abs().mean().item(),
        "max_abs_logprob_diff": (lp_ref - lp_out).abs().max().item(),
        "top1_agree": (ref.argmax(-1) == out.argmax(-1)).float().mean().item(),
        "nll_ref": nll(lp_ref), "nll_out": nll(lp_out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--configs", default="fp32_highest,fp32_default,bf16",
                    help="one process should run one config: XLA caches graphs without keying on matmul precision")
    args = ap.parse_args()
    torch.set_num_threads(64)
    unit_err = unit_test()
    if args.unit:
        return
    name = MODELS[args.model]
    res = {"model": name, "unit_chunk_vs_recurrent": unit_err}

    tok, model = FT.load(name, torch.float32)
    ids = prompt_ids(tok)
    with torch.no_grad():
        t = time.time()
        ref = model(ids, use_cache=False).logits[0]
        res["cpu_fp32_s"] = time.time() - t
    print(f"cpu fp32 forward {res['cpu_fp32_s']:.1f}s", flush=True)

    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    dev = torch_xla.device()

    def run_xla(tag, dtype, precision):
        torch_xla._XLAC._xla_set_mat_mul_precision(precision)
        m = model.to(dtype).to(dev)
        x = ids.to(dev)
        met.clear_all()
        times = []
        with torch.no_grad():
            for i in range(args.reps + 1):
                t = time.time()
                out = m(x, use_cache=False).logits[0]
                xm.mark_step()
                out = out.cpu()
                times.append(time.time() - t)
                print(f"  {tag} run {i}: {times[-1]:.2f}s", flush=True)
        fallbacks = [k for k in met.counter_names() if k.startswith("aten::")]
        r = compare(ref, out, ids)
        r.update(first_run_incl_compile_s=times[0], steady_s=min(times[1:]),
                 compile_count=met.metric_data("CompileTime")[0] if met.metric_data("CompileTime") else None,
                 cpu_fallback_ops=fallbacks)
        res[tag] = r
        print(tag, json.dumps(r), flush=True)
        model.to("cpu")

    cfg = {"fp32_highest": (torch.float32, "highest"), "fp32_default": (torch.float32, "default"),
           "bf16": (torch.bfloat16, "default")}
    for c in args.configs.split(","):
        run_xla("xla_" + c, *cfg[c])
    out = os.path.join(HERE, f"feasibility_{args.model}.json")
    old = json.load(open(out)) if os.path.exists(out) else {}
    old.update(res)
    json.dump(old, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
