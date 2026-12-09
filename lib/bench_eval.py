"""Unmodified benchmarks: CrossCodeEval (Python) and RepoBench v1.1 (Python, cross_file_first), official prompt formats.

CrossCodeEval: follows the official eval.py (amazon-science/cceval): cross-file chunks of the chosen retrieval file
(default line_completion_rg1_bm25.jsonl) written as "# ..." comment blocks within a 512-token budget, then the in-file
prompt left-truncated so that cross-file + prompt <= max_seq_length - 50; greedy, up to 50 new tokens. One deviation:
the official script concatenates two separately tokenized pieces (so a BOS can appear in the middle); here the text is
tokenized once with a single BOS.
RepoBench: official construct_prompt (Repo Name + "# Path:" snippets + in-file path/imports/code; cross-file lines
dropped from the end until the prompt fits max_token_nums), greedy, first non-comment line kept (official run.py uses
sampling at T=0.2; greedy here for determinism).
Settings: ctx (with cross-file context) and noctx (in-file only; for RepoBench the import lines stay).

Per example we save: the generated completion (metrics in bench_metrics.py, official definitions), and teacher-forced
scores of the target identifier (CrossCodeEval: the first identifier of the ground truth, which is always the cross-file
entity the line uses; RepoBench: the gold snippet's identifier in the next line): full = whole name greedy-correct,
prefix = rest of the name correct given its first token, log probs; plus distances (tokens from the last earlier mention
of the name, and from the end of the definition chunk/snippet, to the completion point).
Usage: python bench_eval.py --model m-a-p/transformer_1.3B_baseline --tag transformer --bench cceval --setting ctx
"""

import argparse
import glob
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if not os.environ.get("NO_FLA"):
    import fla  # noqa: F401

from eval_controlled import continues_identifier

CCEVAL = os.path.expandvars("/scratch/$USER") + "/cs239/data/cceval/extracted/python"
# RepoBench parquet files; tpu/tf_eval.py points this at another setting / language / machine
REPOBENCH_GLOB = os.environ.get("REPOBENCH_GLOB", os.path.expandvars("/scratch/$USER") + "/cs239/data/repobench/cross_file_first*.parquet")
OUT = os.path.expanduser("~") + "/project/results/bench"
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def word_re(name):
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")


def load_model(name):
    if name == "nv_hybrid":
        import nv_hybrid
        return AutoTokenizer.from_pretrained(os.path.expandvars("/scratch/$USER") + "/cs239/nv_hf/gpt3-8b"), nv_hybrid.load()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).cuda().eval()
    if model.config.model_type == "mamba2":
        import mamba2_patch
        mamba2_patch.apply(model)
    if os.environ.get("MAMBA_SLOW"):  # force transformers' torch path for Mamba-2 layers
        import transformers.models.mamba2.modeling_mamba2 as mm
        mm.is_fast_path_available = False
    return tok, model


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False).input_ids)


def left_trunc(tok, s, n):
    ids = tok(s, add_special_tokens=False).input_ids
    if len(ids) <= n:
        return s
    return tok.decode(ids[len(ids) - n:])


def cceval_items(tok, setting, max_len, retrieval, comment="#"):
    # comment: line-comment symbol for the cross-file block, as the official eval.py's COMMENT_SYMBOL ("//" for java,
    # csharp, typescript)
    f = f"{CCEVAL}/line_completion_{retrieval}.jsonl" if setting == "ctx" else f"{CCEVAL}/line_completion.jsonl"
    for l in open(f):
        r = json.loads(l)
        cfc_text, chunks = "", []
        if setting == "ctx" and r["crossfile_context"]["list"]:
            init = f"{comment} Here are some relevant code fragments from other files of the repo:\n\n"
            used, body = ntok(tok, init), ""
            for ch in r["crossfile_context"]["list"]:
                add = f"{comment} the below code fragment is found in {ch['filename']}\n"
                add += "\n".join(f"{comment} {cl}" for cl in ch["retrieved_chunk"].split("\n") if cl) + "\n\n"
                n = ntok(tok, add)
                if used + n > 512:
                    break
                chunks.append((len(init) + len(body), len(init) + len(body) + len(add)))
                body += add; used += n
            if body:
                cfc_text = init + body
        budget = max_len - 50 - (ntok(tok, cfc_text) if cfc_text else 0) - 8
        prompt = left_trunc(tok, r["prompt"], budget)
        yield {"id": r["metadata"]["task_id"], "text": cfc_text + prompt, "ctx_len": len(cfc_text), "chunks": chunks,
               "orig_prompt": r["prompt"], "gt": r["groundtruth"],
               "name": (IDENT.match(r["groundtruth"]) or re.match("", "")).group(0),  # "" (no TF score) if not an identifier
               "name_start": 0}


def repobench_items(tok, setting, max_len, levels, comment="#", require_gold=True):
    # comment: "#" for python, "//" otherwise (official construct_prompt)
    # require_gold=False keeps items without a gold snippet (RepoBench in_file: gold_snippet_index = -1); they get an
    # empty name (generation / EM / ES only, no teacher-forced name score)
    import pandas as pd
    fs = sorted(glob.glob(REPOBENCH_GLOB))
    df = pd.concat([pd.read_parquet(f) for f in fs])
    df = df[df.level.isin(levels)]
    max_tokens = max_len - 64
    for i, r in df.reset_index(drop=True).iterrows():
        ctx = list(r["context"])
        gi = int(r["gold_snippet_index"])
        if not 0 <= gi < len(ctx):
            if require_gold:
                continue
            gi, name, m = -1, "", re.match("", "")
        else:
            name = ctx[gi]["identifier"]
            m = word_re(name).search(r["next_line"])
            if not m:
                continue
        cf = f"{comment} Repo Name: {r['repo_name']}\n"
        gold_span = None
        if setting == "ctx":
            for j, s in enumerate(ctx):
                blk = re.sub(r"\n{4,}", "\n\n", f"{comment} Path: {s['path']}\n{s['snippet']}" + "\n\n")
                if j == gi:
                    gold_span = (len(cf), len(cf) + len(blk))
                cf += blk
        inf = re.sub(r"\n{4,}", "\n\n", f"{comment} Path: {r['file_path']}\n{r['import_statement']}\n{r['cropped_code'].rstrip()}\n")
        ex = ntok(tok, cf) + ntok(tok, inf) - max_tokens
        truncated = ex > 0
        if ex > 0:  # official truncation: drop cross-file lines from the end
            lines = cf.split("\n")
            for k in range(len(lines) - 1, -1, -1):
                ex -= ntok(tok, lines[k])
                if ex < 0:
                    break
            cf = "\n".join(lines[:k]) + "\n\n"
            if gold_span and gold_span[1] > len(cf):
                gold_span = None
        if ntok(tok, inf) > max_tokens:
            continue  # in-file part alone does not fit: skipped (counted in the summary)
        text = cf + inf  # (the official 4+ newline normalization is applied per block above)
        yield {"id": f"rb{i}", "level": r["level"], "text": text, "ctx_len": len(cf), "chunks": [gold_span] if gold_span else [],
               "gt": r["next_line"], "name": name, "name_start": m.start(), "orig_prompt": None, "repo": r["repo_name"],
               "truncated": truncated, "gold_kept": gold_span is not None}


def stop_fn_factory(tok, bench, comment="#"):
    def stop(new):
        s = tok.decode(new, skip_special_tokens=True)
        if bench == "repobench":
            lines = [l for l in s.split("\n")]
            done = [l for l in lines[:-1] if l.strip() and not l.strip().startswith(comment)]
            return bool(done)
        if "\n" not in s:
            return False
        head = s[: s.rindex("\n")]
        depth = sum(head.count(c) for c in "([{") - sum(head.count(c) for c in ")]}")
        return depth <= 0
    return stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bench", choices=["cceval", "repobench"], required=True)
    ap.add_argument("--setting", choices=["ctx", "noctx"], required=True)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--retrieval", default="rg1_bm25")
    ap.add_argument("--levels", default="2k,4k")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no_gen", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tok, model = load_model(args.model)
    is_hyb = args.model == "nv_hybrid"
    items = cceval_items(tok, args.setting, args.max_len, args.retrieval) if args.bench == "cceval" else \
        repobench_items(tok, args.setting, args.max_len, args.levels.split(","))
    stop = stop_fn_factory(tok, args.bench)
    out = f"{OUT}/{args.tag}_{args.bench}_{args.setting}.jsonl"
    done = set()
    if os.path.exists(out):  # resume
        for l in open(out):
            try:
                done.add(json.loads(l)["id"])
            except json.JSONDecodeError:
                break
    fout = open(out, "a")
    t0 = time.time()
    n = 0
    with torch.inference_mode():
        for it in items:
            if args.limit and n >= args.limit:
                break
            n += 1
            if it["id"] in done:
                continue
            text, gt, name = it["text"], it["gt"], it["name"]
            row = {"id": it["id"], "name": name, "gt": gt}
            if "level" in it:
                row["level"] = it["level"]
            # teacher-forced identifier scoring on text + the line up to the end of the name
            pre = text + gt[: it["name_start"]]
            enc = tok(pre + name, return_offsets_mapping=True)
            offs = enc.offset_mapping
            row["n_tokens"] = len(enc.input_ids)
            span = [j for j, (a, b) in enumerate(offs) if b > len(pre)]
            ok_span = span and offs[span[-1]][1] == len(pre) + len(name) and offs[span[0]][0] >= len(pre) - 1
            if ok_span:
                first = span[0]
                ids = torch.tensor([enc.input_ids], device="cuda")
                logits = model(ids).logits[0]
                pred = logits[first - 1:].argmax(-1).tolist()
                gold = enc.input_ids[first:]
                lp = torch.log_softmax(logits[first - 1:-1].float(), -1)
                lps = lp[torch.arange(len(gold)), torch.tensor(gold, device="cuda")].tolist()
                match = [p == g for p, g in zip(pred[: len(gold)], gold)]
                ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
                row.update(full=all(match) and ended, prefix=(all(match[1:]) and ended) if len(gold) > 1 else None,
                           logprob=sum(lps), logprob_rest=sum(lps[1:]), name_ntok=len(gold))
                # distances (in tokens) from the last earlier mention of the name / the definition chunk to the call
                ms = [m.end() for m in word_re(name).finditer(pre)]
                tok_end = lambda c: next((j for j, (a, b) in enumerate(offs) if b >= c), first)
                row["d_last"] = first - tok_end(ms[-1]) if ms else None
                defs = [c for c in it["chunks"] if word_re(name).search(text[c[0]:c[1]])]
                row["d_def"] = first - tok_end(defs[-1][1]) if defs else None
                row["name_in_ctx"] = bool(word_re(name).search(text[: it["ctx_len"]]))
                row["name_in_infile"] = bool(word_re(name).search(text[it["ctx_len"]:] + gt[: it["name_start"]]))
            else:
                row["skip_tf"] = True
            if not args.no_gen:
                inp = tok(text, return_tensors="pt").input_ids.cuda()
                if is_hyb:
                    import nv_hybrid
                    new = nv_hybrid.generate(model, inp, 50, stop)
                else:
                    from transformers import StoppingCriteria, StoppingCriteriaList

                    class S(StoppingCriteria):
                        def __call__(self, input_ids, scores, **kw):
                            return stop(input_ids[0, inp.shape[1]:].tolist())
                    g = model.generate(inp, attention_mask=torch.ones_like(inp), max_new_tokens=50, do_sample=False,
                                       stopping_criteria=StoppingCriteriaList([S()]), pad_token_id=tok.eos_token_id)
                    new = g[0, inp.shape[1]:].tolist()
                # decode with the prompt so that leading spaces of the first new token are kept
                p_ids = inp[0].tolist()
                full_txt = tok.decode(p_ids + new, skip_special_tokens=True)
                row["pred"] = full_txt[len(tok.decode(p_ids, skip_special_tokens=True)):]
            fout.write(json.dumps(row) + "\n"); fout.flush()
            if n % 100 == 0:
                print(f"[{args.tag} {args.bench} {args.setting}] {n}  {time.time() - t0:.0f}s", flush=True)
    print(f"[{args.tag} {args.bench} {args.setting}] done {n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
