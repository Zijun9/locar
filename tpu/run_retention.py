"""Experiment A driver: retention attribution on the CrossCodeEval cross-file-only items (CPU, fp32, no TPU).

For every item and every linear layer: at the call position T (= the token before the name), the readout share of the
name's writes per head, each name token's log retention and its decay / erase split, and the per-token log-loss of
the name (summed over name tokens and heads). Name tokens = all tokens of the name's mentions in the cross-file block.
Output: $RESULTS/retention/{tag}.pt (list of dicts, fp16 per-token arrays). Parallel over items with --procs.

  PJRT_DEVICE=CPU python tpu/run_retention.py --tag gdn --procs 4 --threads 12
"""
import argparse
import os
import types

import torch

MODELS = {"gdn": "m-a-p/1.3B-100B-GatedDeltaNet-pure", "deltanet": "m-a-p/1.3B-100B-DeltaNet-pure",
          "gla": "m-a-p/1.3B-100B-GLA-pure", "gdn_h3": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1",
          "gdn_h12": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-12-1", "gdn_h6": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-6-1",
          "gdn_h24": "m-a-p/1.3B-100B-GatedDeltaNet-hybrid-24-1",
          "fh_gla_1.3b": "fla-hub/gla-1.3B-100B", "fh_deltanet_1.3b": "fla-hub/delta_net-1.3B-100B",
          "fh_gla_2.7b": "fla-hub/gla-2.7B-100B", "fh_deltanet_2.7b": "fla-hub/delta_net-2.7B-100B",
          "nv_mamba2": "nv_mamba2"}


class OnTheFly(list):
    """CTX["capture"] stand-in that attributes each layer as it is recorded and keeps only the small results
    (the 8B Mamba-2 records would need ~28 GB per item)."""
    def __init__(self, name_pos, T):
        super().__init__(); self.name_pos, self.T = name_pos, T

    def append(self, rec):
        import retention
        a = retention.layer_attribution(rec, self.name_pos, self.T)
        # tok_loss kept in fp32: summed log-decay values of the 8B model leave the fp16 range
        super().append({k: (v.float() if k == "tok_loss" else v) for k, v in a.items() if k not in ("read", "o_T")})


def items_for(tok):
    import tf_eval
    from bench_eval import word_re
    tf_eval.env_paths("python")
    args = types.SimpleNamespace(bench="cceval", setting="ctx", subset="xfile", max_len=2048, retrieval="rg1_bm25",
                                 levels="", limit=None, gen=False, lang="python", rb_setting="cross_file_first",
                                 placement="official")
    out = []
    for it in tf_eval.bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25"):
        out.append(it)
    by_id = {it["id"]: it for it in out}
    res = []
    for row, job, _ in tf_eval.build_items(tok, args):
        if job is None:
            continue
        it = by_id[row["id"]]
        text, cl, name = it["text"], it["ctx_len"], row["name"]
        pre = text + it["gt"][: it["name_start"]]
        offs = tok(pre + name, return_offsets_mapping=True).offset_mapping
        spans = [(m.start(), m.end()) for m in word_re(name).finditer(text[:cl])]
        pos = sorted({j for j, (a, b) in enumerate(offs) for s, e in spans if a < e and b > s and j < job["first"] - 1})
        res.append({"id": row["id"], "ids": job["ids"], "first": job["first"], "name_pos": pos, "ctx_end_char": cl,
                    "offs": offs})
    return res


def items_rbxfile(tok):
    """RepoBench cross-file-only items (rbxfile.py): prompt + gold line prefix + name, name positions in the block."""
    import rbxfile
    import tf_eval
    from bench_eval import word_re
    tf_eval.env_paths("python")      # sets the RepoBench data path
    res = []
    for it in rbxfile.items(tok, "xfile"):
        text, cl, name = it["text"], it["ctx_len"], it["name"]
        offs = tok(text + name, return_offsets_mapping=True).offset_mapping
        spans = [(m.start(), m.end()) for m in word_re(name).finditer(text[:cl])]
        pos = sorted({j for j, (a, b) in enumerate(offs) for s, e in spans if a < e and b > s and j < it["first"] - 1})
        res.append({"id": it["id"], "ids": it["ids"], "first": it["first"], "name_pos": pos, "ctx_end_char": cl})
    return res


def work(args, shard):
    import fla_torch as FT
    import retention
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    FT.patch_fla()
    if args.tag.startswith("nv_"):
        import nv_models
        tok, model, _ = nv_models.load(args.tag, torch.float32, "cpu")
    else:
        tok = AutoTokenizer.from_pretrained(MODELS[args.tag])
        model = AutoModelForCausalLM.from_pretrained(MODELS[args.tag], torch_dtype=torch.float32).eval()
    out = []
    for k, it in enumerate(shard):
        T = it["first"] - 1
        FT.CTX.clear()
        FT.CTX["capture"] = OnTheFly(it["name_pos"], T)
        try:
            with torch.no_grad():
                model(torch.tensor([it["ids"]]), use_cache=False)
            layers = list(FT.CTX["capture"])
        finally:
            FT.CTX.clear()
        out.append({"id": it["id"], "T": T, "name_pos": it["name_pos"], "layers": layers,
                    "tokens": tok.convert_ids_to_tokens(it["ids"][: T + 1])})
        if k % 10 == 0:
            print(f"[{args.tag} pid {os.getpid()}] {k}/{len(shard)}", flush=True)
    # hand back a file path, not the tensors: thousands of small tensors through the pool's fd sharing hit
    # "Too many open files" on the 8B model
    d = os.path.join(os.environ.get("RESULTS", "results_tpu"), "retention")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f".{args.tag}_part{os.getpid()}.pt")
    torch.save(out, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=list(MODELS))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bench", default="cceval", choices=["cceval", "rbxfile"])
    args = ap.parse_args()
    import fla_torch as FT
    FT.patch_fla()
    from transformers import AutoTokenizer
    if args.tag.startswith("nv_"):
        import nv_models
        tok = AutoTokenizer.from_pretrained(nv_models.tokenizer_path())
    else:
        tok = AutoTokenizer.from_pretrained(MODELS[args.tag])
    src = items_for(tok) if args.bench == "cceval" else items_rbxfile(tok)
    items = [it for it in src if it["name_pos"]][: args.limit]
    print(f"[{args.tag}] {len(items)} items with name tokens in the cross-file block", flush=True)
    import multiprocessing as mp
    shards = [items[i::args.procs] for i in range(args.procs)]
    with mp.get_context("spawn").Pool(args.procs) as pool:
        parts = pool.starmap(work, [(args, s) for s in shards])
    res = []
    for p in parts:
        res += torch.load(p, weights_only=False)
        os.remove(p)
    res = sorted(res, key=lambda x: x["id"])
    out_dir = os.path.join(os.environ.get("RESULTS", "results_tpu"), "retention")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{args.tag}{'' if args.bench == 'cceval' else '_' + args.bench}.pt")
    torch.save(res, path)
    print(f"[{args.tag}] wrote {len(res)} items to {path} ({os.path.getsize(path) / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
