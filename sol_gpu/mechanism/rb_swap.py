"""Layer-set state restore on RepoBench cross-file-only (same 344 targets as rb_xfile.py), with layer sets picked on
CrossCodeEval (no re-picking). Prompt = context + in-file + gold line prefix + name. Donor state = right after the last
context snippet mentioning the name (real) or the same prefix with the name replaced by a dummy (control). Configs:
the given sets, all linear layers, N random sets of 5. Only examples the model gets wrong as is are kept.
Usage: python rb_swap.py --model ... --tag gdn --sets "pick:10,17,18,20,21" """
import os
import argparse
import copy
import json
import random
import re

import torch

import fla  # noqa: F401
from bench_eval import load_model, repobench_items, word_re
from eval_controlled import continues_identifier
from mask_hybrid import _clone

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--n_random", type=int, default=20)
    args = ap.parse_args()
    tok, model = load_model(args.model)
    nl = len(model.model.layers)
    fixed = {k: [int(x) for x in v.split(",")] for k, v in (p.split(":") for p in args.sets.split(";"))}
    rng = random.Random(0)
    for r in range(args.n_random):
        fixed[f"rand{r}"] = sorted(rng.sample(range(nl), 5))
    fout = open(f"{OUT}/{args.tag}_rbswap.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in repobench_items(tok, "ctx", 2048, ["2k", "4k"]):
            cf, inf, gt = it["text"][:it["ctx_len"]], it["text"][it["ctx_len"]:], it["gt"]
            tgt = None
            for m in re.finditer(r"[A-Za-z_]\w*", gt):
                w = m.group(0)
                if word_re(w).search(cf) and not word_re(w).search(inf + gt[:m.start()]) and \
                        len(tok(w, add_special_tokens=False).input_ids) >= 2:
                    tgt = (w, m.start()); break
            if tgt is None:
                continue
            w, s = tgt
            wr = word_re(w)
            text = cf + inf + gt[:s]
            enc = tok(text + w, return_offsets_mapping=True)
            offs = enc.offset_mapping
            span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
            if len(span) < 2 or offs[span[-1]][1] != len(text) + len(w):
                continue
            first = span[0]
            # end of the last "# Path:" snippet that mentions the name
            starts = [mm.start() for mm in re.finditer(r"# Path: ", cf)] + [len(cf)]
            m_end = None
            for a, b in zip(starts[:-1], starts[1:]):
                if wr.search(cf[a:b]):
                    m_end = b
            if m_end is None:
                continue
            c1 = next(j for j, (a, b) in enumerate(offs) if a >= m_end and j > 0)
            c2 = next((j for j, (a, b) in enumerate(offs) if a >= len(cf + inf) and j > 0), first)
            c2 = min(c2, first - 1)
            if not c1 < c2:
                continue
            ids = torch.tensor([enc.input_ids], device="cuda")
            gold = enc.input_ids[first:]

            def run(kv):
                pred = model(ids[:, c2:], past_key_values=kv, use_cache=True).logits[0, first - 1 - c2:].argmax(-1).tolist()
                match = [p == g for p, g in zip(pred[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                return int(all(match[1:]) and ended)
            pkv = model(ids[:, :c1], use_cache=True).past_key_values
            lin = [i for i, l in enumerate(pkv.layers) if getattr(l, "state", None) and l.state.get("recurrent_state") is not None]
            pre = {i: _clone(pkv.layers[i].state["recurrent_state"]) for i in lin}
            pkv = model(ids[:, c1:c2], past_key_values=pkv, use_cache=True).past_key_values
            post = copy.deepcopy(pkv)
            if run(copy.deepcopy(post)):
                continue  # right as is
            dummy = "zq" + w[::-1].lower().strip("_")
            ckv = model(tok(wr.sub(dummy, (cf + inf)[:m_end]), return_tensors="pt").input_ids.cuda(), use_cache=True).past_key_values
            pre_c = {i: _clone(ckv.layers[i].state["recurrent_state"]) for i in lin}; del ckv
            row = {"id": it["id"], "name": w}
            for cname, layers in {"all": lin, **fixed}.items():
                for src, suf in ((pre, ""), (pre_c, "_ctrl")):
                    kv = copy.deepcopy(post)
                    for i in layers:
                        if i in lin:
                            kv.layers[i].state["recurrent_state"] = _clone(src[i])
                    row[cname + suf] = run(kv)
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
    print(f"[{args.tag} rbswap] done {n}", flush=True)


if __name__ == "__main__":
    main()
