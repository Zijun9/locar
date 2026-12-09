"""Where is the name lost? Layer-wise state restore on unmodified CrossCodeEval (name only in the cross-file context).

Prompt = [prefix up to the end of the context chunk that mentions the name] + [span: rest of the context and the
in-file code] + [call line up to the name] + name (teacher-forced). The natural run processes the span; then, for a set
of linear layers, their recurrent state is put back to what it was right before the span (i.e. those layers 'forget
nothing and learn nothing' over the span) and only the call line is re-run. If restoring layer k alone recovers the
name, layer k held the name and lost it over the span. Other layers keep their natural states (a single-layer intervention).
Configs: none, all linear layers, each single linear layer, consecutive blocks of 6 layers; each also with a control
donor (*_ctrl): the pre-span state from the same prefix with the name replaced by a dummy identifier, so a rescue that
only comes from dropping the span's interference shows up in the control too.
Usage: python raw_swap.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn"""
import argparse
import copy
import json
import os

import torch

import fla  # noqa: F401
from bench_eval import cceval_items, load_model, word_re
from eval_controlled import continues_identifier
from mask_hybrid import _clone

OUT = os.path.expanduser("~") + "/project/results/bench_mech"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--sets", default="", help="only these configs, e.g. 'top:10,17,18,20,21;mid:17,18,19,20,21'")
    ap.add_argument("--n_random", type=int, default=0, help="also N random sets of the same size as the first set")
    args = ap.parse_args()
    tok, model = load_model(args.model)
    nl = len(model.model.layers)
    fixed = None
    if args.sets:
        fixed = {k: [int(x) for x in v.split(",")] for k, v in (p.split(":") for p in args.sets.split(";"))}
        import random
        rng = random.Random(0); first_set = next(iter(fixed.values()))
        for r in range(args.n_random):
            fixed[f"rand{r}"] = sorted(rng.sample(range(nl), len(first_set)))
        print("sets", fixed, flush=True)
    fout = open(f"{OUT}/{args.tag}_swap{'sets' if fixed else ''}.jsonl", "w")
    n = 0
    with torch.inference_mode():
        for it in cceval_items(tok, "ctx", 2048, "rg1_bm25"):
            if n >= args.limit:
                break
            text, name, cl = it["text"], it["name"], it["ctx_len"]
            w = word_re(name)
            if not w.search(text[:cl]) or w.search(text[cl:]):
                continue
            ends = [b for a, b in it["chunks"] if w.search(text[a:b])]
            if not ends:
                continue
            m_end, line_start = ends[-1], text.rfind("\n") + 1
            enc = tok(text + name, return_offsets_mapping=True)
            offs = enc.offset_mapping
            span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
            if len(span) < 2 or offs[span[-1]][1] != len(text) + len(name):
                continue
            first = span[0]
            c1 = next(j for j, (a, b) in enumerate(offs) if a >= m_end and j > 0)
            c2 = next(j for j, (a, b) in enumerate(offs) if a >= line_start and j > 0)
            if not c1 < c2 < first:
                continue
            ids = torch.tensor([enc.input_ids], device="cuda")
            gold = enc.input_ids[first:]
            pkv = model(ids[:, :c1], use_cache=True).past_key_values
            lin = [i for i, l in enumerate(pkv.layers) if getattr(l, "state", None) and l.state.get("recurrent_state") is not None]
            pre = {i: _clone(pkv.layers[i].state["recurrent_state"]) for i in lin}
            pkv = model(ids[:, c1:c2], past_key_values=pkv, use_cache=True).past_key_values
            post = copy.deepcopy(pkv)
            # control donor: same prefix with the name replaced everywhere before the span (no name to restore)
            dummy = "zq" + name[::-1].lower().strip("_")
            ctrl = w.sub(dummy, text[:m_end])
            c_ids = tok(ctrl, return_tensors="pt").input_ids.cuda()
            ckv = model(c_ids, use_cache=True).past_key_values
            pre_c = {i: _clone(ckv.layers[i].state["recurrent_state"]) for i in lin}
            del ckv
            configs = {"none": [], "all": lin}
            for i in lin:
                configs[f"L{i}"] = [i]
            for b in range(0, nl, 6):
                configs[f"B{b}-{b+5}"] = [i for i in lin if b <= i < b + 6]
            row = {"id": it["id"], "name": name, "span_tokens": c2 - c1}
            if fixed:
                configs = {"none": [], "all": lin, **{k: [i for i in v if i in lin] for k, v in fixed.items()}}
            for cname, layers in list(configs.items()):
                if cname != "none":
                    configs[cname + "_ctrl"] = layers
            for cname, layers in configs.items():
                kv = copy.deepcopy(post)
                src = pre_c if cname.endswith("_ctrl") else pre
                for i in layers:
                    kv.layers[i].state["recurrent_state"] = _clone(src[i])
                o = model(ids[:, c2:], past_key_values=kv, use_cache=True)
                pred = o.logits[0, first - 1 - c2:].argmax(-1).tolist()
                match = [p == g for p, g in zip(pred[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                row[cname] = int(all(match[1:]) and ended)
            fout.write(json.dumps(row) + "\n"); fout.flush()
            n += 1
            if n % 50 == 0:
                print(f"[{args.tag} swap] {n}", flush=True)
    print(f"[{args.tag} swap] done {n}", flush=True)


if __name__ == "__main__":
    main()
