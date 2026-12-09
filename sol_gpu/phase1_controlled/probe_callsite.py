"""Table 4: call-site probe. Does each layer, at the token right before the name, still know which name comes next?

Each example has 8 candidates: the correct name + 7 other names defined in the same prompt (the 16 intervening defs).
score(c) = (A h) . (B e_c), h = layer output at the call site (def16 prompt), e_c = mean input embedding of c's tokens,
A, B are 64 x d. Softmax over the 8, cross-entropy, weight decay, early stop on val. Split by repo 70/10/20.
e_c uses each model's output (readout) embedding: tied for Transformer/GLA/DeltaNet, lm_head for the GDN family.
Negatives for the def16 probe are intervening defs whose name occurs exactly once in the prompt (only in their own
def), so "which names are mentioned more" can't give the answer away.
Controls (chance = 12.5%):
  nodef    same h positions but the target def removed; negatives are names absent from that prompt too
           (defs 17-32, which are not in a 16-def prompt), so presence/absence gives nothing away
  shuffled training labels shuffled
  oldest   label = the oldest intervening def (placed right after the target), negatives = 7 other defs;
           high accuracy here would mean the probe can read "oldest def" without knowing what the call needs

Usage: python probe_callsite.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn
"""

import argparse
import json
import random

import torch
import torch.nn.functional as F
import re

from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
HIDDEN_DIR = os.path.expandvars("/scratch/$USER") + "/cs239/hidden"
RES = os.path.expanduser("~") + "/project/results/controlled"
OUT = os.path.expanduser("~") + "/project/sol_gpu/results/phase1_controlled/probe"


def readout_embedding(model_id):
    """Output embedding read straight from safetensors (no model build): lm_head if untied, else the input table."""
    import glob
    path = snapshot_download(model_id)
    found = {}
    for f in sorted(glob.glob(f"{path}/*.safetensors")):
        with safe_open(f, "pt") as st:
            for key in ("lm_head.weight", "model.embeddings.weight"):
                if key in st.keys():
                    found[key] = st.get_tensor(key).float()
    return found.get("lm_head.weight", found.get("model.embeddings.weight"))


def split_by_repo(repos, seed=0):
    uniq = sorted(set(repos))
    random.Random(seed).shuffle(uniq)
    n = len(uniq)
    tr, va = set(uniq[: int(0.7 * n)]), set(uniq[int(0.7 * n): int(0.8 * n)])
    return ["train" if r in tr else "val" if r in va else "test" for r in repos]


def train_probe(H, E, y, split, shuffle=False, rank=64, epochs=300, seed=0, wd=1e-2, return_train=False):
    """H [N,d], E [N,8,d], y [N]. Returns test acc, per-example test correctness, val acc."""
    g = torch.Generator().manual_seed(seed)
    tr = torch.tensor([s == "train" for s in split])
    va = torch.tensor([s == "val" for s in split])
    te = torch.tensor([s == "test" for s in split])
    mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-4
    H = (H - mu) / sd
    emu, esd = E[tr].reshape(-1, E.shape[-1]).mean(0), E[tr].reshape(-1, E.shape[-1]).std(0) + 1e-4
    E = (E - emu) / esd
    ytr = y.clone()
    if shuffle:
        ytr[tr] = ytr[tr][torch.randperm(int(tr.sum()), generator=g)]
    d = H.shape[1]
    A = (torch.randn(rank, d, generator=g) / d ** 0.5).cuda().requires_grad_()
    B = (torch.randn(rank, d, generator=g) / d ** 0.5).cuda().requires_grad_()
    opt = torch.optim.AdamW([A, B], lr=1e-3, weight_decay=wd)
    H, E, ytr, y = H.cuda(), E.cuda(), ytr.cuda(), y.cuda()

    def scores(idx):
        return torch.einsum("nr,nkr->nk", H[idx] @ A.T, E[idx] @ B.T)

    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(scores(tr), ytr[tr])
        loss.backward()
        opt.step()
        with torch.no_grad():
            v = (scores(va).argmax(-1) == y[va]).float().mean().item()
        if v > best:
            best, best_state, bad = v, (A.detach().clone(), B.detach().clone()), 0
        else:
            bad += 1
            if bad > 40:
                break
    with torch.no_grad():
        A.data, B.data = best_state
        ok = (scores(te).argmax(-1) == y[te]).cpu()
        if return_train:
            tr_acc = (scores(tr).argmax(-1) == ytr[tr]).float().mean().item()
            return ok.float().mean().item(), ok, best, tr_acc
    return ok.float().mean().item(), ok, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pos", default="call", choices=["call", "first"],
                    help="call = token before the name; first = the first name token (candidates then use the "
                         "embedding of the rest of the name, without its first token)")
    args = ap.parse_args()
    import os
    os.makedirs(OUT, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    emb = readout_embedding(args.model)

    recs = {}
    for l in open(DATA):
        r = json.loads(l)
        recs[r["id"]] = r
    evals = {json.loads(l)["id"]: json.loads(l) for l in open(f"{RES}/{args.tag}.jsonl")}
    pre = "first_" if args.pos == "first" else ""
    hd = torch.load(f"{HIDDEN_DIR}/{args.tag}_{pre}def16.pt")
    hn = torch.load(f"{HIDDEN_DIR}/{args.tag}_{pre}nodef16.pt")
    ids = hd["ids"]

    def vec(c):
        t = tok(c, add_special_tokens=False).input_ids
        if args.pos == "first" and len(t) > 1:
            t = t[1:]
        return emb[t].mean(0)

    def count(name, text):
        return len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text))

    def build(label, pool, rng):
        cands = [label] + rng.sample(pool, 7)
        rng.shuffle(cands)
        return torch.stack([vec(c) for c in cands]), cands.index(label)

    rng = random.Random(0)
    keep, E, y, En, yn, Eo, yo, repos, model_ok = [], [], [], [], [], [], [], [], []
    for k, i in enumerate(ids):
        r = recs[i]
        d16, p16 = r["distractor_names"][:16], r["prompts"]["def16"]
        once = [n for n in d16 if count(n, p16) == 1]
        absent = [n for n in r["distractor_names"][16:32] if count(n, r["prompts"]["nodef16"]) == 0]
        if len(once) < 7 or len(absent) < 7 or len(d16) < 8:
            continue
        keep.append(k)
        e, t = build(r["name"], once, rng); E.append(e); y.append(t)
        e, t = build(r["name"], absent, rng); En.append(e); yn.append(t)
        e, t = build(d16[0], d16[1:], rng); Eo.append(e); yo.append(t)
        repos.append(r["repo"])
        model_ok.append(evals[i]["def16"]["prefix"])
    E, y, En, yn, Eo, yo = (torch.stack(E), torch.tensor(y), torch.stack(En), torch.tensor(yn),
                            torch.stack(Eo), torch.tensor(yo))
    hd["h"], hn["h"] = hd["h"][keep], hn["h"][keep]
    split = split_by_repo(repos)
    model_ok = torch.tensor(model_ok)
    te = torch.tensor([s == "test" for s in split])
    print(f"[{args.tag}] n={len(keep)} of {len(ids)} split train/val/test = "
          f"{split.count('train')}/{split.count('val')}/{split.count('test')}")

    n_layers = hd["h"].shape[1]
    rows = []
    for layer in range(n_layers):
        acc, ok, val = train_probe(hd["h"][:, layer].float(), E, y, split)
        acc_nodef, _, _ = train_probe(hn["h"][:, layer].float(), En, yn, split)
        acc_shuf, _, _ = train_probe(hd["h"][:, layer].float(), E, y, split, shuffle=True)
        acc_old, _, _ = train_probe(hd["h"][:, layer].float(), Eo, yo, split)
        wrong = ~model_ok[te]
        rem_wrong = ok[wrong].float().mean().item() if wrong.any() else float("nan")
        rows.append({"layer": layer, "test_acc": acc, "val_acc": val, "nodef_acc": acc_nodef,
                     "shuffled_acc": acc_shuf, "oldest_acc": acc_old, "remembered_but_wrong": rem_wrong,
                     "n_model_wrong_test": int(wrong.sum()),
                     "probe_acc_when_model_right": ok[~wrong].float().mean().item() if (~wrong).any() else float("nan")})
        print(f"[{args.tag}] layer {layer:2d}  probe {acc:.3f}  val {val:.3f}  nodef {acc_nodef:.3f}  "
              f"shuffled {acc_shuf:.3f}  oldest {acc_old:.3f}  right-when-model-wrong {rem_wrong:.3f}", flush=True)
    best = max(rows, key=lambda r: r["val_acc"])
    summary = {"model": args.model, "tag": args.tag, "n_test": int(te.sum()),
               "model_acc_test_prefix": model_ok[te].float().mean().item(),
               "best_layer_by_val": best["layer"], "best": best, "layers": rows}
    summary["pos"] = args.pos
    json.dump(summary, open(f"{OUT}/{args.tag}{'_first' if args.pos == 'first' else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
