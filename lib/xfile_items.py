"""Shared iterator over cross-file-only targets for the mechanism scripts.
cceval: CrossCodeEval rg1 BM25 prompt, name only in the cross-file block (the 363 / 358 set).
repobench: RepoBench cross_file_first 2k+4k, first identifier (2+ tokens) of the gold line that occurs in the context but
not in the in-file prompt or earlier in the line (the 344 / 396 set); the gold line prefix is part of the prompt.
Yields dict(id, text, name, m_end, line_start, ctx_len): m_end = end of the last context chunk naming the target,
line_start = start of the line being completed (CCEval) / of the gold line prefix (RepoBench)."""
import re

from bench_eval import cceval_items, repobench_items, word_re


def xfile_items(tok, bench, max_len=2048):
    if bench == "cceval":
        for it in cceval_items(tok, "ctx", max_len, "rg1_bm25"):
            text, name, cl = it["text"], it["name"], it["ctx_len"]
            w = word_re(name)
            if not w.search(text[:cl]) or w.search(text[cl:]):
                continue
            ends = [b for a, b in it["chunks"] if w.search(text[a:b])]
            if ends:
                yield {"id": it["id"], "text": text, "name": name, "m_end": ends[-1],
                       "line_start": text.rfind("\n") + 1, "ctx_len": cl}
        return
    for it in repobench_items(tok, "ctx", max_len, ["2k", "4k"]):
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
        starts = [mm.start() for mm in re.finditer(r"# Path: ", cf)] + [len(cf)]
        m_end = None
        for a, b in zip(starts[:-1], starts[1:]):
            if word_re(w).search(cf[a:b]):
                m_end = b
        if m_end is None:
            continue
        yield {"id": it["id"], "text": cf + inf + gt[:s], "name": w, "m_end": m_end, "line_start": len(cf + inf),
               "ctx_len": len(cf)}
