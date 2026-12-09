"""Selective-fix gate (gold-free): for every CrossCodeEval Python item (official prompt), the share of each linear
layer's output at the last prompt token that is read from the writes of the cross-file block (retention.block_readout).
No knowledge of the target name is used. CPU only.
Output $RESULTS/gate/{tag}.pt: {id: float16 [layers, heads]}.
  PJRT_DEVICE=CPU python tpu/run_gate.py --tag gdn --procs 4 --threads 12
"""
import argparse
import os

import torch

from run_retention import MODELS


def work(args, shard):
    import fla_torch as FT
    import retention
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    FT.patch_fla()
    tok = AutoTokenizer.from_pretrained(MODELS[args.tag])
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.tag], torch_dtype=torch.float32).eval()
    out = {}
    for n, it in enumerate(shard):
        enc = tok(it["text"], return_offsets_mapping=True)
        ids, offs = enc.input_ids, enc.offset_mapping
        block = [j for j, (a, b) in enumerate(offs) if b <= it["ctx_len"] and b > 0]
        if not block:
            out[it["id"]] = None
            continue
        _, recs = retention.capture_forward(model, ids)
        T = len(ids) - 1
        out[it["id"]] = torch.stack([retention.block_readout(r, block, T) for r in recs]).half()
        if n % 50 == 0:
            print(f"[{args.tag} pid {os.getpid()}] {n}/{len(shard)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=list(MODELS))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--lang", default="python", choices=["python", "java", "lca"])
    ap.add_argument("--only_ids", default="", help="file with one item id per line: only these items")
    ap.add_argument("--bench", default="cceval", choices=["cceval", "rbxfile", "rbimport"],
                    help="rbxfile / rbimport: RepoBench items of rbxfile.py (prompt = official prompt + gold line prefix)")
    args = ap.parse_args()
    import fla_torch as FT
    import tf_eval
    FT.patch_fla()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[args.tag])
    tf_eval.env_paths(args.lang)
    if args.bench == "cceval":
        src = tf_eval.bench_eval.cceval_items(tok, "ctx", 2048, "rg1_bm25", comment=tf_eval.comment_sym(args.lang))
    else:
        import rbxfile
        src = rbxfile.items(tok, args.bench[2:])
    only = {l.strip() for l in open(args.only_ids)} if args.only_ids else None
    items = [{"id": it["id"], "text": it["text"], "ctx_len": it["ctx_len"]} for it in src
             if only is None or it["id"] in only][: args.limit]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(args.procs) as pool:
        parts = pool.starmap(work, [(args, items[i::args.procs]) for i in range(args.procs)])
    res = {k: v for p in parts for k, v in p.items()}
    d = os.path.join(os.environ.get("RESULTS", "results_tpu"), "gate")
    os.makedirs(d, exist_ok=True)
    name = args.tag + ("" if args.bench == "cceval" else "_" + args.bench) + ("" if args.lang == "python" else "_" + args.lang)
    torch.save(res, os.path.join(d, f"{name}.pt"))
    print(f"[{args.tag}] {len(res)} items -> {d}/{name}.pt", flush=True)


if __name__ == "__main__":
    main()
