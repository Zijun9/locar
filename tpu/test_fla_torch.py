"""Checks for fla_torch against fla's own naive (pure-torch, token-by-token) references, on CPU in fp32.

  python test_fla_torch.py                  # op-level tests (seconds)
  python test_fla_torch.py --models gdn,gla # + full-model tests: patched chunked forward vs fla naive recurrence
                                            #   swapped in, and prefill-then-continue through past_key_values
Run with PJRT_DEVICE=CPU, HF_HOME=~/hf HF_HUB_OFFLINE=1 PYTHONPATH=../lib/shims:. from tpu/.
"""
import argparse
import sys

import torch
import torch.nn.functional as F

import fla_torch as FT

TOL = 1e-4
fails = []


def check(name, a, b, tol=TOL):
    err = (a.float() - b.float()).abs().max().item()
    ok = err <= tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: max abs diff {err:.2e}")
    if not ok:
        fails.append(name)


def inputs(case, B=2, T=200, H=2, K=32, V=48, gk=False):
    torch.manual_seed(0)
    q = torch.randn(B, T, H, K)
    if case == "correlated":   # near-identical keys, beta ~ 1, slow decay: hard case for the intra-chunk inverse
        k = torch.randn(1, 1, H, K) + 0.2 * torch.randn(B, T, H, K)
        beta = 0.9 + 0.1 * torch.rand(B, T, H)
        g = -torch.rand(B, T, H, K if gk else 1).squeeze(-1) * 0.01
    else:
        k = torch.randn(B, T, H, K)
        beta = torch.rand(B, T, H)
        g = F.logsigmoid(torch.randn(B, T, H, K if gk else 1)).squeeze(-1) / (16 if gk else 3)
    v = torch.randn(B, T, H, V)
    return q, k, v, beta, g


def op_tests():
    from fla.ops.delta_rule.naive import delta_rule_recurrence
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
    from fla.ops.gla.naive import naive_recurrent_gla
    hf = lambda x: x.transpose(1, 2)
    for case in ("random", "correlated"):
        # gated delta rule (q,k l2-normed as in the models)
        q, k, v, beta, g = inputs(case)
        q, k = FT.l2norm(q), FT.l2norm(k)
        h0 = torch.randn(2, 2, 32, 48) * 0.1
        ref, ref_S = naive_recurrent_gated_delta_rule(q, k, v, beta, g, initial_state=h0, output_final_state=True)
        o, S = FT.delta_rule(q, k, v, beta, g, initial_state=h0, output_final_state=True)
        check(f"GDN [{case}] output", o, ref); check(f"GDN [{case}] final state", S, ref_S)
        # split into two calls through the state, and single-token steps at the end
        o1, S1 = FT.delta_rule(q[:, :77], k[:, :77], v[:, :77], beta[:, :77], g[:, :77], initial_state=h0, output_final_state=True)
        o2, S2 = FT.delta_rule(q[:, 77:199], k[:, 77:199], v[:, 77:199], beta[:, 77:199], g[:, 77:199], initial_state=S1, output_final_state=True)
        o3, S3 = FT.delta_rule(q[:, 199:], k[:, 199:], v[:, 199:], beta[:, 199:], g[:, 199:], initial_state=S2, output_final_state=True)
        check(f"GDN [{case}] split 77+122+1 output", torch.cat([o1, o2, o3], 1), ref); check(f"GDN [{case}] split final state", S3, ref_S)
        # the layer-facing op: gate / beta / l2norm in kernel, [B,H,V,K] state
        A_log, dt_bias = torch.randn(2), torch.randn(2)
        a, b_logit = torch.randn(2, 200, 2), torch.randn(2, 200, 2)
        qr, kr = torch.randn(2, 200, 2, 32), torch.randn(2, 200, 2, 32)
        gg = -A_log.exp() * F.softplus(a + dt_bias)
        ref, ref_S = naive_recurrent_gated_delta_rule(FT.l2norm(qr), FT.l2norm(kr), v, b_logit.sigmoid(), gg, initial_state=h0, output_final_state=True)
        o, S = FT._gdn_op(qr, kr, v, a, b_logit, initial_state=h0.transpose(-1, -2), output_final_state=True,
                          use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias,
                          use_beta_sigmoid_in_kernel=True, state_v_first=True)
        check(f"GDN op [{case}] (in-kernel gate, v-first state)", o, ref); check(f"GDN op [{case}] state", S.transpose(-1, -2), ref_S)
        # plain delta rule
        q, k, v, beta, _ = inputs(case)
        q, k = FT.l2norm(q), FT.l2norm(k)
        ref, ref_S = delta_rule_recurrence(hf(q), hf(k), hf(v), hf(beta), initial_state=h0, output_final_state=True)
        o, S = FT._dn_op(q, k, v, beta, initial_state=h0, output_final_state=True)
        check(f"DeltaNet [{case}] output", o, hf(ref)); check(f"DeltaNet [{case}] state", S, ref_S)
        # GLA, per-key decay
        q, k, v, _, gk = inputs(case, gk=True)
        ref, ref_S = naive_recurrent_gla(q, k, v, gk, initial_state=h0, output_final_state=True)
        o, S = FT._gla_op(q, k, v, gk, initial_state=h0.transpose(-1, -2), output_final_state=True, state_v_first=True)
        check(f"GLA [{case}] output", o, ref); check(f"GLA [{case}] state", S.transpose(-1, -2), ref_S)
        o1, S1 = FT.gla(q[:, :130], k[:, :130], v[:, :130], gk[:, :130], initial_state=h0, output_final_state=True)
        o2, S2 = FT.gla(q[:, 130:], k[:, 130:], v[:, 130:], gk[:, 130:], initial_state=S1, output_final_state=True)
        check(f"GLA [{case}] split 130+70", torch.cat([o1, o2], 1), ref); check(f"GLA [{case}] split state", S2, ref_S)
    # strong GLA decay (logsigmoid of large negative logits / 16 over a 64-token chunk): overflow check
    torch.manual_seed(1)
    q, k, v = torch.randn(1, 128, 2, 32), torch.randn(1, 128, 2, 32), torch.randn(1, 128, 2, 48)
    gk = F.logsigmoid(torch.randn(1, 128, 2, 32) * 4 - 6) / 16 * 20
    ref, _ = naive_recurrent_gla(q, k, v, gk)
    o, _ = FT.gla(q, k, v, gk)
    check("GLA strong decay", o, ref)
    # short conv: whole sequence vs prefix + cache + single steps
    x, w = torch.randn(2, 40, 12), torch.randn(12, 1, 4)
    y, c = FT.causal_conv(x, w, None, "silu", None, True)
    ref = F.silu(F.conv1d(F.pad(x.transpose(1, 2), (3, 0)), w, groups=12)).transpose(1, 2)
    check("short conv", y, ref)
    y1, c1 = FT.causal_conv(x[:, :30], w, None, "silu", None, True)
    y2, c2 = FT.causal_conv(x[:, 30:39], w, None, "silu", c1, True)
    y3, c3 = FT.causal_conv(x[:, 39:], w, None, "silu", c2, True)
    check("short conv split 30+9+1", torch.cat([y1, y2, y3], 1), ref); check("short conv cache", c3, c)
    # intra-chunk inverse
    N = torch.randn(3, 64, 64).tril(-1) * 0.3
    check("unit lower inverse", FT.unit_lower_inverse(N) @ (N + torch.eye(64)), torch.eye(64).expand(3, 64, 64))


MODELS = {
    "transformer": "m-a-p/transformer_1.3B_baseline", "gdn": "m-a-p/1.3B-100B-GatedDeltaNet-pure",
    "gla": "m-a-p/1.3B-100B-GLA-pure", "dn": "m-a-p/1.3B-100B-DeltaNet-pure",
    "gdn31": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1", "gdn121": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1",
}


def model_tests(tags):
    import glob, os
    import fla.layers.delta_net as L_dn
    import fla.layers.gated_deltanet as L_gdn
    import fla.layers.gla as L_gla
    from fla.ops.delta_rule.naive import delta_rule_recurrence
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
    from fla.ops.gla.naive import naive_recurrent_gla
    torch.set_num_threads(64)
    here = os.path.dirname(os.path.abspath(__file__))
    text = "".join(open(f).read() for f in sorted(glob.glob(os.path.join(here, "..", "lib", "*.py"))))
    for tag in tags:
        tok, model = FT.load(MODELS.get(tag, tag))          # a tag above or any HF model id
        ids = torch.tensor([tok(text).input_ids[:600]])
        with torch.no_grad():
            full = model(ids, use_cache=False).logits[0]
            out = model(ids[:, :350], use_cache=True)
            pkv = out.past_key_values
            cont = model(ids[:, 350:599], past_key_values=pkv, use_cache=True)
            step = model(ids[:, 599:], past_key_values=cont.past_key_values, use_cache=True)
            pieces = torch.cat([out.logits[0], cont.logits[0], step.logits[0]], 0)
            check(f"{tag}: prefill 350 + continue 249 + 1 step vs one pass", pieces, full, 2e-3)
            # fla's naive token-by-token recurrences swapped in for the chunked ops (state layouts as fla's)
            saved = (L_gdn.chunk_gated_delta_rule, L_dn.chunk_delta_rule, L_gla.chunk_gla)

            def gdn_ref(q, k, v, g, beta, A_log=None, dt_bias=None, initial_state=None, output_final_state=False, **kw):
                gg = -A_log.float().exp() * F.softplus(g.float() + dt_bias.float())
                return naive_recurrent_gated_delta_rule(FT.l2norm(q), FT.l2norm(k), v, beta.float().sigmoid(), gg)[0], None

            def dn_ref(q, k, v, beta, initial_state=None, output_final_state=False, **kw):
                q, k = FT.l2norm(q), FT.l2norm(k)
                hf = lambda x: x.transpose(1, 2)
                return hf(delta_rule_recurrence(hf(q), hf(k), hf(v), hf(beta), output_final_state=False)[0]), None

            def gla_ref(q, k, v, g=None, initial_state=None, output_final_state=False, **kw):
                return naive_recurrent_gla(q, k, v, g)[0], None
            L_gdn.chunk_gated_delta_rule, L_dn.chunk_delta_rule, L_gla.chunk_gla = gdn_ref, dn_ref, gla_ref
            ref = model(ids, use_cache=False).logits[0]
            L_gdn.chunk_gated_delta_rule, L_dn.chunk_delta_rule, L_gla.chunk_gla = saved
            check(f"{tag}: chunked patch vs fla naive recurrence (full model, 600 tok)", full, ref, 2e-3)
            top1 = (full.argmax(-1) == ref.argmax(-1)).float().mean().item()
            nll = F.cross_entropy(full[:-1], ids[0, 1:]).item()
            print(f"     {tag}: top-1 agreement {top1:.4f}, NLL {nll:.3f}")
        del model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    args = ap.parse_args()
    FT.patch_fla()
    op_tests()
    if args.models:
        model_tests(args.models.split(","))
    print("FAILED:", fails if fails else "none")
    sys.exit(1 if fails else 0)
