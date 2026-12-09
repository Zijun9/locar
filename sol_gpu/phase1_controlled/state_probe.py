"""Figure A (state probe, readout A): after which intervening definition does the name stop being readable
from each linear layer's state?

For each def16 example:
  1. one full pass, recording every GatedDeltaNet layer's query q at the call site (token before the name)
  2. one segmented pass with the cache: after the target def, after each of the 16 intervening defs, and at the call,
     take each linear layer's state S and compute r = S q_call (what the model's own call-site query would read out),
     concatenated over heads.
  3. per layer, train the same 8-way bilinear probe as the call-site probe on r (all checkpoints pooled, split by repo),
     and report test accuracy per checkpoint.
Candidates are the target + intervening defs 1..7, so every candidate has been read into the state by
checkpoint "after def 7"; only checkpoints from there on are reported (earlier ones would let the probe pick
"the one already seen"). Readout B (probe-learned query) is not done: it needs full states, ~400 MB per example.

Only GatedDeltaNet-family models (gdn, gdn_h3, gdn_h12); attention layers of hybrids are skipped here.
Usage: python state_probe.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn
"""

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import fla  # noqa: F401
import fla.layers.gated_deltanet as gdn_mod

from probe_callsite import readout_embedding, split_by_repo, train_probe

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
OUT = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/state_probe"
CACHE = os.path.expandvars("/scratch/$USER") + "/cs239/state_readouts"
FIRST_REPORTED = 8  # checkpoint index of "after def 7" (0 = after target)

_REC = {"on": False, "qs": []}
_orig = gdn_mod.chunk_gated_delta_rule


def _wrapped(*a, **kw):
    if _REC["on"]:
        _REC["qs"].append(kw["q"].detach())
    return _orig(*a, **kw)


gdn_mod.chunk_gated_delta_rule = _wrapped


def linear_layers(model):
    return [i for i, l in enumerate(model.model.layers) if hasattr(l.attn, "A_log")]


def collect(model, tok, recs, tag, pos="call"):
    lin = linear_layers(model)
    out = {"ids": [], "repos": [], "names": [], "dnames": [], "r": []}
    with torch.inference_mode():
        for n, r in enumerate(recs):
            prompt = r["prompts"]["def16"]
            enc = tok(prompt + r["name"], return_offsets_mapping=True)
            offs = enc.offset_mapping
            first = [j for j, (a, b) in enumerate(offs) if b > len(prompt)][0]
            # pos=call: query of the token before the name; pos=first: query of the first name token, which is where
            # m-a-p models actually retrieve the rest of the name (they rarely produce the first token themselves)
            end = first + 1 if pos == "first" else first
            ids = torch.tensor([enc.input_ids[:end]], device="cuda")
            # block starts: 0, then every "\n\n# Path: " ; 18 blocks = target, 16 defs, current file
            starts, p = [], prompt.find("\n\n# Path: ")
            while p != -1:
                starts.append(p + 2)
                p = prompt.find("\n\n# Path: ", p + 1)
            if len(starts) != 17:
                continue
            cuts = [next(j for j, (a, b) in enumerate(offs) if a >= s and j > 0) for s in starts] + [end]

            # 1. call-site queries
            _REC["on"], _REC["qs"] = True, []
            model(ids, use_cache=False)
            _REC["on"] = False
            qcall = [F.normalize(q[0, -1].float(), dim=-1) for q in _REC["qs"]]  # per linear layer [H, K]
            assert len(qcall) == len(lin)

            # 2. segmented pass, read states at each checkpoint
            pkv, prev, reads = None, 0, []
            for c in cuts:
                o = model(ids[:, prev:c], past_key_values=pkv, use_cache=True)
                pkv, prev = o.past_key_values, c
                row = []
                for qi, li in enumerate(lin):
                    S = pkv.layers[li].state["recurrent_state"][0].float()  # [H, V, K] (state_v_first)
                    row.append(torch.einsum("hvk,hk->hv", S, qcall[qi]).flatten().half().cpu())
                reads.append(torch.stack(row))  # [n_lin, H*V]
            out["r"].append(torch.stack(reads[FIRST_REPORTED:]))  # [10 ckpts (after def 8 .. call), n_lin, H*V]
            out["ids"].append(r["id"]); out["repos"].append(r["repo"]); out["names"].append(r["name"])
            out["dnames"].append(r["distractor_names"][:16])
            if n % 50 == 0:
                print(f"[{tag}] collect {n}/{len(recs)}", flush=True)
    out["r"] = torch.stack(out["r"])
    out["lin"] = lin
    out["trimmed"] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--pos", default="call", choices=["call", "first"])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--suffix", default="", help="added to the output name, e.g. _big")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--wd", type=float, default=1e-2)
    args = ap.parse_args()
    tagf = args.tag + ("_first" if args.pos == "first" else "") + args.suffix
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    emb = readout_embedding(args.model)  # same candidate space as the call-site probe

    cpath = f"{CACHE}/{tagf}.pt"
    if os.path.exists(cpath):
        data = torch.load(cpath)
    else:
        recs = [json.loads(l) for l, _ in zip(open(args.data), range(args.limit))]
        data = collect(model, tok, recs, args.tag, args.pos)
        torch.save(data, cpath)
    del model
    torch.cuda.empty_cache()

    # candidates exactly as in the call-site probe
    rng = random.Random(0)
    E, y = [], []
    for name, dn in zip(data["names"], data["dnames"]):
        cands = [name] + [x for x in dn[:7]]
        rng.shuffle(cands)
        y.append(cands.index(name))
        def ids_of(c):
            t = tok(c, add_special_tokens=False).input_ids
            return t[1:] if args.pos == "first" and len(t) > 1 else t  # pos=first: the rest of the name
        E.append(torch.stack([emb[ids_of(c)].mean(0) for c in cands]))
    E, y = torch.stack(E), torch.tensor(y)
    split = split_by_repo(data["repos"])
    R = data["r"]  # [N, T, L, D]
    N, T, L, D = R.shape
    print(f"[{args.tag}] N={N} checkpoints={T} linear layers={L}", flush=True)

    # pool checkpoints: example i at checkpoint t keeps example i's split
    split_p = [s for s in split for _ in range(T)]
    Ep, yp = E.repeat_interleave(T, 0), y.repeat_interleave(T, 0)
    te_mask = torch.tensor([s == "test" for s in split])
    grid, shuf, train = [], [], []
    trimmed = data.get("trimmed", False)
    for li in range(L):
        H = R[:, :, li].reshape(N * T, D).float()
        _, ok, _, tr = train_probe(H, Ep, yp, split_p, rank=args.rank, wd=args.wd, epochs=600, return_train=True)
        acc_s, _, _ = train_probe(H, Ep, yp, split_p, rank=args.rank, wd=args.wd, epochs=600, shuffle=True)
        ok = ok.view(int(te_mask.sum()), T).float().mean(0)
        ok = ok if trimmed else ok[FIRST_REPORTED:]
        grid.append(ok.tolist()); shuf.append(acc_s); train.append(tr)
        print(f"[{args.tag}] layer {data['lin'][li]:2d}: " + " ".join(f"{a:.2f}" for a in ok.tolist())
              + f"  | train {tr:.2f} shuffled {acc_s:.2f}", flush=True)
    json.dump({"model": args.model, "linear_layers": data["lin"], "n": N,
               "checkpoints": ([f"after def {i}" for i in range(1, 17)] + ["call site"])[FIRST_REPORTED - 1:],
               "pos": args.pos, "test_acc": grid, "shuffled_acc": shuf, "train_acc": train,
               "rank": args.rank, "wd": args.wd}, open(f"{OUT}/{tagf}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
