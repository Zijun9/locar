"""Teacher-forced target-identifier scoring on TPU (torch_xla), data-parallel over the 4 chips of a v4-8.

Same items and the same per-example fields as lib/bench_eval.py (full, prefix, logprob, logprob_rest, name_ntok,
d_last, d_def, name_in_ctx, name_in_infile, n_tokens; no generation), so the analysis scripts read the output as is.
Prompts are right-padded to a few fixed lengths (--buckets) so XLA compiles one graph per bucket; in a causal model
padding after the last real token changes none of the logits that are read (attention is causal, recurrent states
only flow forward), which test_tf_eval.py checks against unpadded CPU runs.

Subsets: --subset all (every item) or xfile (the cross-file-only set of bench_remember.md: name in the cross-file
context, not in the in-file prompt, 2+ name tokens; chosen from the ctx prompt, so noctx runs score the same ids).
Output: $RESULTS/bench/{tag}_{bench}_{setting}.jsonl (resumes: ids already there are skipped).

  source tpu/env_tpu.sh
  python tpu/tf_eval.py --model m-a-p/1.3B-100B-GatedDeltaNet-pure --tag gdn --bench cceval --setting ctx --subset xfile
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "lib"), os.path.join(HERE, "..", "lib", "shims")]

import torch  # noqa: E402

import fla_torch  # noqa: E402
import fla_torch as FT  # noqa: E402

fla_torch.patch_fla()
import bench_eval  # noqa: E402
from bench_eval import word_re  # noqa: E402
from eval_controlled import continues_identifier  # noqa: E402


def env_paths(lang, rb_setting="cross_file_first"):
    bench_eval.CCEVAL = os.path.join(os.environ.get("CCEVAL_DIR", os.path.expanduser("~/data/cceval/extracted")), lang)
    bench_eval.REPOBENCH_GLOB = os.path.join(os.environ.get("REPOBENCH_DIR", os.path.expanduser("~/data/repobench")),
                                             lang, "data", f"{rb_setting}-*.parquet")
    return os.path.join(os.environ.get("RESULTS", os.path.join(HERE, "..", "results_tpu")), "bench")


def comment_sym(lang):
    """Line-comment symbol of the cross-file block. "lca" is Long Code Arena converted to the CrossCodeEval format
    (Python; build_lca_cceval.py), read like a CrossCodeEval language from $CCEVAL_DIR/lca."""
    return "#" if lang in ("python", "lca") else "//"


_KW = set(__import__("keyword").kwlist)


def place(it, mode, tok, max_len):
    """Prompt-placement variants (experiment B1; CrossCodeEval). The official prompt is [cross-file block][in-file
    prompt ending mid-line]. Returns (text, ctx_start, ctx_end, chunks) for the variant:
      near   : the cross-file block moved to the start of the line being completed (same tokens, reordered), so
               nothing separates it from the call but the partial line
      repeat : official + one comment line before the partial line listing the block's identifiers in order of first
               appearance (JRT-Prompt 2407.05483 repeats the whole context; here only the names), with the in-file
               part left-truncated by as many tokens
    """
    text, cl = it["text"], it["ctx_len"]
    if mode == "official" or cl == 0:
        return text, 0, cl, it["chunks"]
    cf, inf = text[:cl], text[cl:]
    ls = inf.rfind("\n") + 1                       # start of the partial line inside the in-file part
    if mode == "near":
        new = inf[:ls] + cf + inf[ls:]
        return new, ls, ls + cl, [(a + ls, b + ls) for a, b in it["chunks"]]
    if mode in ("sig", "sig_rep", "sig_cand"):
        # P2: keep only signature-like lines of each cross-file snippet; in-file part untouched
        keep_re = re.compile(r"^\s*(import\s|from\s+\S+\s+import\s|def\s|async\s+def\s|class\s|@)"
                             r"|^[A-Za-z_][\w\.]*\s*(:[^=]*)?=(?!=)|^\s*self\.\w+\s*(:[^=]*)?=(?!=)")
        lines, kept = cf.split("\n"), []
        cand = set()
        if mode == "sig_cand":   # (c): also keep snippet lines containing a gold-free candidate identifier
            body0 = [l[2:] for l in lines if l.startswith("# ") and
                     not l.startswith(("# the below code fragment is found in", "# Here are some relevant code fragments"))]
            cand = set(_filtered_names(body0, inf[:ls], inf[ls:]))
        for l in lines:
            if not l.startswith("# ") or l.startswith(("# the below code fragment is found in",
                                                       "# Here are some relevant code fragments")):
                kept.append(l)                                  # headers, blank separators
            elif keep_re.match(l[2:]) or (cand and cand & set(re.findall(r"[A-Za-z_]\w*", l[2:]))):
                kept.append(l)
        new_cf = "\n".join(kept)
        if mode == "sig_rep":
            body = [l[2:] for l in lines if l.startswith("# ") and
                    not l.startswith(("# the below code fragment is found in", "# Here are some relevant code fragments"))]
            names = _filtered_names(body, inf[:ls], inf[ls:])
            if names:
                new_cf = new_cf.rstrip("\n") + "\n# " + " ".join(names) + "\n\n"
        span = len(new_cf)
        return new_cf + inf, 0, span, [(0, span)]
    if mode in ("repeat", "repeat_filt", "trim"):
        seen = []
        body = [l[2:] for l in cf.split("\n") if l.startswith("# ") and
                not l.startswith(("# the below code fragment is found in", "# Here are some relevant code fragments"))]
        if mode in ("repeat", "trim"):
            for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", "\n".join(body)):
                if w not in seen and w not in _KW:
                    seen.append(w)
        else:
            seen = _filtered_names(body, inf[:ls], inf[ls:])
        line = "# " + " ".join(seen) + "\n"
        n_add = len(tok(line, add_special_tokens=False).input_ids)
        head = inf[:ls]
        ids = tok(head, add_special_tokens=False).input_ids
        head = tok.decode(ids[min(n_add, len(ids)):]) if n_add < len(ids) else ""
        # trim: control for repeat -- the same in-file tokens removed, no line inserted
        new = cf + head + (line if mode != "trim" else "") + inf[ls:]
        return new, 0, cl, it["chunks"]
    if mode in ("filt_end", "read_twice"):
        # filt_end  : the repeat_filt identifier list as one comment line at the END of the cross-file block (before
        #             the in-file code) instead of right before the call line
        # read_twice: JRT-style (2407.05483) the whole cross-file block fed twice, the second copy right before the
        #             in-file code
        # both keep the length budget by left-truncating the in-file part by as many tokens as were added
        ls = inf.rfind("\n") + 1
        if mode == "filt_end":
            body = [l[2:] for l in cf.split("\n") if l.startswith("# ") and
                    not l.startswith(("# the below code fragment is found in", "# Here are some relevant code fragments"))]
            add = "# " + " ".join(_filtered_names(body, inf[:ls], inf[ls:])) + "\n\n"
        else:
            add = cf
        a_ids = tok(add, add_special_tokens=False).input_ids
        ids = tok(inf[:ls], add_special_tokens=False).input_ids
        if len(a_ids) > len(ids):   # in-file head too short: left-truncate the added text instead
            add = tok.decode(a_ids[len(a_ids) - len(ids):]) if ids else ""
            a_ids = a_ids[len(a_ids) - len(ids):]
        head = tok.decode(ids[len(a_ids):])
        return cf + add + head + inf[ls:], 0, cl, it["chunks"]
    raise ValueError(mode)


def _filtered_names(body, infile_head, partial):
    """repeat_filt: block identifiers consistent with the cursor, using only the prompt (never the target): those that
    follow the same receiver as the partial line ("x." -> names seen after "x." in the block); if none, identifiers of
    the 3 block lines most similar (BM25) to the partial line and the 2 lines before it. At most 20."""
    ident = r"[A-Za-z_][A-Za-z0-9_]*"
    out = []
    m = re.search(r"(" + ident + r")\s*\.\s*$", partial)
    if m:
        for w in re.findall(r"\b" + re.escape(m.group(1)) + r"\s*\.\s*(" + ident + ")", "\n".join(body)):
            if w not in out and w not in _KW:
                out.append(w)
    if not out:
        import math
        q = re.findall(ident, "\n".join(infile_head.split("\n")[-3:]) + " " + partial)
        docs = [re.findall(ident, l) for l in body]
        N = max(1, len(docs)); avg = sum(map(len, docs)) / N or 1.0
        df = {}
        for d in docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        def bm25(d):
            sc = 0.0
            for w in set(q):
                f = d.count(w)
                if f:
                    idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                    sc += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(d) / avg))
            return sc
        top = sorted(range(len(docs)), key=lambda i: -bm25(docs[i]))[:3]
        for i in top:
            for w in docs[i]:
                if w not in out and w not in _KW:
                    out.append(w)
    return out[:20]


def build_items(tok, args):
    """CPU side: prompts, tokenization and every model-independent field, as in bench_eval.main."""
    def gen(setting):
        if args.bench == "cceval":
            return bench_eval.cceval_items(tok, setting, args.max_len, args.retrieval,
                                           comment=comment_sym(args.lang))
        return bench_eval.repobench_items(tok, setting, args.max_len, args.levels.split(","),
                                          comment=comment_sym(args.lang),
                                          require_gold=args.rb_setting != "in_file")

    keep = None
    if args.subset == "xfile":
        keep = set()
        for it in gen("ctx"):
            text, name = it["text"], it["name"]
            pre = text + it["gt"][: it["name_start"]]
            w = word_re(name)
            if w.search(text[: it["ctx_len"]]) and not w.search(text[it["ctx_len"]:] + it["gt"][: it["name_start"]]):
                offs = tok(pre + name, return_offsets_mapping=True).offset_mapping
                if sum(1 for a, b in offs if b > len(pre)) >= 2:      # name_ntok >= 2
                    keep.add(it["id"])
    tgt = None
    if getattr(args, "target_pred", None):
        # score the plain run's own predicted first identifier instead of the gold name (gold-free gate features)
        tgt = {}
        for l in open(args.target_pred):
            r = json.loads(l)
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", r.get("pred") or "")
            if m:
                tgt[r["id"]] = m.group(1)
    items = []
    for it in gen(args.setting):
        if keep is not None and it["id"] not in keep:
            continue
        if tgt is not None:
            if it["id"] not in tgt:
                continue
            it = dict(it, name=tgt[it["id"]], gt=tgt[it["id"]], name_start=0)
        if args.limit and len(items) >= args.limit:
            break
        gt, name = it["gt"], it["name"]
        # buckets (name in the cross-file block / in the in-file part) always from the official layout
        off_text, off_cl = it["text"], it["ctx_len"]
        text, c0, c1, chunks = place(it, getattr(args, "placement", "official"), tok, args.max_len)
        row = {"id": it["id"], "name": name, "gt": gt}
        for key in ("level", "truncated", "gold_kept"):      # RepoBench: prompt cut to max_len? gold snippet still in?
            if key in it:
                row[key] = it[key]
        pre = text + gt[: it["name_start"]]
        enc = tok(pre + name, return_offsets_mapping=True)
        offs = enc.offset_mapping
        row["n_tokens"] = len(enc.input_ids)
        span = [j for j, (a, b) in enumerate(offs) if b > len(pre)]
        ok_span = span and offs[span[-1]][1] == len(pre) + len(name) and offs[span[0]][0] >= len(pre) - 1
        job = None
        if ok_span:
            first = span[0]
            ms = [m.end() for m in word_re(name).finditer(pre)]
            tok_end = lambda c: next((j for j, (a, b) in enumerate(offs) if b >= c), first)
            row["d_last"] = first - tok_end(ms[-1]) if ms else None
            defs = [c for c in chunks if word_re(name).search(text[c[0]:c[1]])]
            row["d_def"] = first - tok_end(defs[-1][1]) if defs else None
            row["name_in_ctx"] = bool(word_re(name).search(off_text[:off_cl]))
            row["name_in_infile"] = bool(word_re(name).search(off_text[off_cl:] + gt[: it["name_start"]]))
            row["name_in_new_block"] = bool(word_re(name).search(text[c0:c1]))      # diagnostic only
            if ms:   # diagnostics: newline / keyword / whitespace tokens between the last mention and the call
                import analyze_retention as AR
                toks = tok.convert_ids_to_tokens(enc.input_ids[tok_end(ms[-1]) + 1:first])
                row["n_nlkw_between"] = sum(AR.tok_type(t_) in ("newline", "keyword", "whitespace") for t_ in toks)
            job = {"ids": enc.input_ids, "first": first}
            if getattr(args, "protect", None):
                # B3: tokens after the cross-file block (and before the name) of the chosen types
                types = set(args.protect_types.split(","))
                import analyze_retention as AR
                toks = tok.convert_ids_to_tokens(enc.input_ids)
                blk_end = max([j for j, (a, b) in enumerate(offs) if b <= c1 and b > 0], default=-1)
                job["protect"] = [j for j in range(blk_end + 1, first) if AR.tok_type(toks[j]) in types]
        else:
            row["skip_tf"] = True
        items.append((row, job, tok(text).input_ids if args.gen else None))
    return items


def bucket_len(n, buckets):
    for b in buckets:
        if n <= b:
            return b
    return -(-n // 256) * 256


def finish_row(row, job, pred, lp_next, tok, top=None):
    """pred[t] = argmax next token after position t, lp_next[t] = log p(ids[t+1] | ids[:t+1]); as bench_eval."""
    ids, first = job["ids"], job["first"]
    gold = ids[first:]
    pred = pred[first - 1:]
    lps = lp_next[first - 1:len(ids) - 1]
    match = [p == g for p, g in zip(pred[: len(gold)], gold)]
    ended = not continues_identifier(tok.convert_ids_to_tokens(pred[len(gold)]))
    row.update(full=all(match) and ended, prefix=(all(match[1:]) and ended) if len(gold) > 1 else None,
               logprob=float(sum(lps)), logprob_rest=float(sum(lps[1:])), name_ntok=len(gold),
               minlp=float(min(lps)) if lps else None)
    if top is not None:      # the model's own top-1 log-prob at the call position (gold-free; gate for selective fixes)
        row["top1_lp_call"] = float(top[first - 1])
    return row


def score_batch(model, batch, L, dev, pad_id, slots=0, tries=None):
    """batch: list of jobs, all padded to L. Returns per job (pred list, lp_next list), computed on device.
    slots > 0: only positions first-1 ... first-1+slots-1 go through the LM head (fla_torch.CTX["lm_pos"]), which
    is all finish_row reads (slots >= name tokens + 1); needed for the 256k-vocab 8B models.
    tries (trie_bias.ItemTrie per real job, with TRIE = (lam, hard)): pred from the trie rule at the name positions
    (teacher-forced: the fragment comes from the given tokens); log-probs stay those of the plain model."""
    import torch_xla.core.xla_model as xm
    x = torch.full((len(batch), L), pad_id, dtype=torch.long)
    if slots:
        pos = torch.stack([torch.clamp(torch.arange(slots) + j["first"] - 1, max=len(j["ids"]) - 1) for j in batch])
    else:
        pos = torch.arange(L).expand(len(batch), L)
    full_tgt = torch.full((len(batch), L + 1), pad_id, dtype=torch.long)
    for i, j in enumerate(batch):
        n = len(j["ids"])
        x[i, :n] = torch.tensor(j["ids"])
        full_tgt[i, : n - 1] = torch.tensor(j["ids"][1:])
    tgt = full_tgt.gather(1, pos)
    with torch.no_grad():
        if slots:
            FT.CTX["lm_pos"] = pos.to(dev)
        if PROTECT:
            m = torch.zeros(len(batch), L)
            for i, j in enumerate(batch):
                m[i, j.get("protect", [])] = 1.0
            FT.CTX["protect"] = {"layers": PROTECT["layers"], "mask": m.to(dev), "s": PROTECT["s"],
                                 "erase_only": PROTECT.get("erase_only", False)}
            FT.CTX["layer_i"] = 0
        try:
            logits = model(x.to(dev), use_cache=False).logits.float()
        finally:
            FT.CTX.pop("lm_pos", None); FT.CTX.pop("protect", None); FT.CTX.pop("layer_i", None)
        lsm = torch.log_softmax(logits, -1)
        lp = lsm.gather(-1, tgt.to(dev)[..., None])[..., 0]
        top = lsm.max(-1).values
        pred = logits.argmax(-1)
        xm.mark_step()
        pred, lp, top = pred.cpu(), lp.cpu(), top.cpu()
        if tries:
            lg = logits.cpu()
            for i, tr in enumerate(tries):
                ids, first = batch[i]["ids"], batch[i]["first"]
                for k in range(lg.shape[1]):
                    p_ = int(pos[i, k]) if slots else k
                    if first - 1 <= p_ < len(ids) and (not slots or k == 0 or int(pos[i, k - 1]) != p_):
                        pred[i, k] = tr.choose(lg[i, k], tr.vi.text(ids[max(0, p_ - 40):p_ + 1]), TRIE[0], TRIE[1],
                                               use_tail=False)
    if not slots:
        return [(pred[i].tolist(), lp[i].tolist(), top[i].tolist()) for i in range(len(batch))]
    res = []
    for i, j in enumerate(batch):
        P, LP, TOP = [0] * len(j["ids"]), [0.0] * len(j["ids"]), [0.0] * len(j["ids"])
        for k, p_ in enumerate(pos[i].tolist()):
            if p_ < len(j["ids"]):
                P[p_], LP[p_], TOP[p_] = int(pred[i, k]), float(lp[i, k]), float(top[i, k])
        res.append((P, LP, TOP))
    return res


PROTECT = None   # set in worker from --protect
TRIE = None      # (lam, hard), set in worker from --trie_lam / --trie_hard


def _lm_head_gather_hook(module, args):
    """Forward pre-hook on the output embedding: keep only the hidden states at CTX["lm_pos"] ([B, P])."""
    pos = FT.CTX.get("lm_pos")
    if pos is None:
        return None
    h = args[0]
    return (h.gather(1, pos[..., None].expand(-1, -1, h.shape[-1])),) + tuple(args[1:])


def worker(rank, args, items_path, out_dir):
    import torch_xla
    import torch_xla.runtime as xr
    if args.xla_cache:
        xr.initialize_cache(os.path.expanduser(args.xla_cache), readonly=xr.global_ordinal() != 0)
    rank, world = xr.global_ordinal(), xr.world_size()
    dev = torch_xla.device()
    torch_xla._XLAC._xla_set_mat_mul_precision(args.precision)
    data = torch.load(items_path, weights_only=False)
    mine = [(i, r, j, p) for k, (i, r, j, p) in enumerate(data["items"]) if k % world == rank]
    part = open(os.path.join(out_dir, f"part{rank}.jsonl"), "a")      # rows are written as soon as they are complete

    def emit(i, r):
        part.write(json.dumps({"_i": i, **r}) + "\n"); part.flush()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    import nv_models
    if nv_models.is_nv(args.model):
        tok, model, family = nv_models.load(args.model, dtype, dev)
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).eval().to(dev)
        family = "fla"
    slots = args.lm_slots
    global PROTECT
    if args.protect:
        PROTECT = {"layers": {int(x) for x in args.protect.split(",")}, "s": args.protect_s,
                   "erase_only": args.protect_erase_only}
    if slots:
        model.get_output_embeddings().register_forward_pre_hook(_lm_head_gather_hook)
    tries = {}
    if args.trie_lam is not None or args.trie_hard:
        # identifier trie from the prompt only (never the gold line): trie_bias.py
        import trie_bias
        global TRIE
        TRIE = (args.trie_lam or 0.0, args.trie_hard)
        assert args.gen and slots, "--trie_* needs --gen and --lm_slots > 0 (logits come to the host)"
        vi = trie_bias.VocabIndex(tok)
        tries = {i: trie_bias.ItemTrie(vi, tok.decode(p, skip_special_tokens=True)) for i, _, _, p in mine}
    pad_id = tok.eos_token_id
    buckets = [int(b) for b in args.buckets.split(",")]
    groups = {}
    rows = {i: r for i, r, _, _ in mine}
    for i, r, j, _ in mine:
        if j is not None:
            groups.setdefault(bucket_len(len(j["ids"]), buckets), []).append((i, r, j))
    t0, done = time.time(), 0
    for L in sorted(groups):
        g = groups[L]
        for s in range(0, len(g), args.batch):
            chunk = g[s:s + args.batch]
            jobs = [j for _, _, j in chunk]
            while len(jobs) < args.batch:          # keep the batch shape fixed (one graph per bucket)
                jobs.append(jobs[0])
            need = max(len(j["ids"]) - j["first"] + 1 for j in jobs)       # name tokens + 1
            res = score_batch(model, jobs, L, dev, pad_id, (max(slots, -(-need // 16) * 16) if slots else 0),
                              [tries[i] for i, _, _ in chunk] if tries else None)
            for (i, r, j), (pred, lp, top) in zip(chunk, res):
                finish_row(r, j, pred, lp, tok, top)
                if not args.gen:
                    emit(i, r)
            done += len(chunk)
            if rank == 0 and (s // args.batch) % 20 == 0:
                print(f"[rank0 {args.tag}] bucket {L}: {done}/{len(mine)} {time.time() - t0:.0f}s", flush=True)
    if not args.gen:
        for i, r, j, _ in mine:
            if j is None:
                emit(i, r)
    if args.gen:   # greedy generation, static shapes (static_gen.py), as bench_eval: up to 50 tokens + stop rule
        import static_gen
        stop = bench_eval.stop_fn_factory(tok, args.bench, comment_sym(args.lang))
        t1 = time.time()
        todo = sorted(mine, key=lambda m: bucket_len(len(m[3]), buckets))

        def finish(i, r, p_ids, new):
            full_txt = tok.decode(p_ids + new, skip_special_tokens=True)
            r["pred"] = full_txt[len(tok.decode(p_ids, skip_special_tokens=True)):]
            emit(i, r)
        if args.gen_batch > 1 and family == "fla":
            # batched static decoding: one bucket per batch, the batch shape kept fixed (padded with repeats)
            k = 0
            for L in sorted({bucket_len(len(m[3]), buckets) for m in todo}):
                grp = [m for m in todo if bucket_len(len(m[3]), buckets) == L]
                for s0 in range(0, len(grp), args.gen_batch):
                    part_ = grp[s0:s0 + args.gen_batch]
                    ids_list = [m[3] for m in part_]
                    ids_list += [ids_list[0]] * (args.gen_batch - len(ids_list))
                    pick = None
                    if tries:
                        trs = [tries[m[0]] for m in part_]
                        trs += [trs[0]] * (args.gen_batch - len(trs))
                        pick = lambda rows, new, trs=trs: [trs[b].choose(rows[b], trs[b].vi.text(new[b]), *TRIE)
                                                           for b in range(len(trs))]
                    outs = static_gen.generate_batch(model, ids_list, stop, 50, bucket=L, eos_id=tok.eos_token_id,
                                                     device=dev, pick=pick)
                    for (i, r, _, p_ids), new in zip(part_, outs):
                        finish(i, r, p_ids, new)
                    k += len(part_)
                    if rank == 0:
                        print(f"[rank0 {args.tag}] gen {k}/{len(mine)} {time.time() - t1:.0f}s", flush=True)
        else:
            for k, (i, r, _, p_ids) in enumerate(todo):
                new = static_gen.generate(model, p_ids, stop, 50, bucket=bucket_len(len(p_ids), buckets),
                                          eos_id=tok.eos_token_id, device=dev, family=family)
                finish(i, r, p_ids, new)
                if rank == 0 and k % 50 == 0:
                    print(f"[rank0 {args.tag}] gen {k}/{len(mine)} {time.time() - t1:.0f}s", flush=True)
    part.close()
    print(f"[rank{rank} {args.tag}] {len(mine)} items in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bench", choices=["cceval", "repobench"], default="cceval")
    ap.add_argument("--setting", choices=["ctx", "noctx"], required=True)
    ap.add_argument("--lang", default="python")
    ap.add_argument("--subset", choices=["all", "xfile"], default="all")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--retrieval", default="rg1_bm25")
    ap.add_argument("--levels", default="2k,4k")
    ap.add_argument("--rb_setting", default="cross_file_first", choices=["cross_file_first", "cross_file_random", "in_file"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--buckets", default="512,1024,1536,2048")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--precision", choices=["default", "high", "highest"], default="default")
    ap.add_argument("--xla_cache", default="", help="persistent XLA cache dir (off by default: it grew to 11 GB on the shared disk)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--gen", action="store_true", help="also generate (greedy, 50 tokens) -> row['pred']")
    ap.add_argument("--gen_batch", type=int, default=1, help="prompts decoded together (fla models; same tokens as 1)")
    ap.add_argument("--protect", default=None, help="B3: comma-separated linear-layer indices to protect")
    ap.add_argument("--protect_types", default="newline,keyword,whitespace", help="token types protected (B3)")
    ap.add_argument("--protect_s", type=float, default=0.5, help="kept fraction of beta (GDN/DN) or decay (GLA)")
    ap.add_argument("--protect_erase_only", action="store_true",
                    help="B3 v2 (GDN/DN): scale only the erase term a(I - s b k k^T), keep the write b k v^T")
    ap.add_argument("--target_pred", default=None,
                    help="jsonl with a 'pred' per id: score that prediction's first identifier instead of the gold name")
    ap.add_argument("--placement", choices=["official", "near", "repeat", "repeat_filt", "trim", "filt_end", "read_twice", "sig", "sig_rep",
                                            "sig_cand"],
                    default="official",
                    help="CrossCodeEval prompt layout (experiment B1); suffix the output with --suffix")
    ap.add_argument("--trie_lam", type=float, default=None,
                    help="identifier-trie logit bonus (trie_bias.py; needs --gen --gen_batch > 1); also applied to the "
                         "teacher-forced prediction")
    ap.add_argument("--trie_hard", action="store_true", help="trie rule as a hard mask instead of a bonus")
    ap.add_argument("--lm_slots", type=int, default=None,
                    help="LM head only on this many positions from the name start (default 32 for the 8B models, 0 = all)")
    args = ap.parse_args()
    out_dir = env_paths(args.lang, args.rb_setting)
    os.makedirs(out_dir, exist_ok=True)
    bench = args.bench + ("" if args.lang == "python" else "_" + args.lang) + \
        ("" if args.bench == "cceval" or args.rb_setting == "cross_file_first" else "_" + args.rb_setting)
    name = f"{args.tag}_{bench}_{args.setting}{args.suffix}.jsonl"
    out = os.path.join(out_dir, name)
    from transformers import AutoTokenizer
    import nv_models
    if args.lm_slots is None:
        args.lm_slots = 32 if nv_models.is_nv(args.model) else 0
    tok = AutoTokenizer.from_pretrained(nv_models.tokenizer_path() if nv_models.is_nv(args.model) else args.model)
    t = time.time()
    items = build_items(tok, args)
    # resume: rows already in the output, or finished by an interrupted run (work dir parts)
    work = out + ".work"
    os.makedirs(work, exist_ok=True)
    done = set()
    for f in [out] + [os.path.join(work, x) for x in os.listdir(work)]:
        if os.path.exists(f):
            for l in open(f):
                try:
                    done.add(json.loads(l)["id"])
                except json.JSONDecodeError:   # a line cut off by a kill
                    continue
    todo = [(gi,) + x for gi, x in enumerate(items) if x[0]["id"] not in done]
    print(f"[{args.tag}] {len(items)} items ({len(todo)} to score), prompts built in {time.time() - t:.0f}s", flush=True)
    tmp = os.path.join(work, "items.pt")
    t = time.time()
    if todo:
        torch.save({"items": todo}, tmp)
        import torch_xla
        t = time.time()
        torch_xla.launch(worker, args=(args, tmp, work))
    rows = []
    for f in sorted(os.listdir(work)):
        if f.endswith(".jsonl"):
            for l in open(os.path.join(work, f)):
                try:
                    rows.append(json.loads(l))
                except json.JSONDecodeError:   # a line cut off by a kill
                    pass
    rows.sort(key=lambda r: r.pop("_i"))
    with open(out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for f in os.listdir(work):
        os.remove(os.path.join(work, f))
    os.rmdir(work)
    print(f"[{args.tag}] wrote {len(rows)} rows to {out} in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
