"""RepoBench Python items for the TPU fixes, built exactly as on Sol.

xfile  : the cross-file-only targets of sol_gpu/benchmarks/rb_xfile.py / sol_gpu/fixes/rb_fix.py (cross_file_first, 2k+4k, official prompt
         and truncation): the first identifier in the gold next line that occurs in the cross-file context but not in the
         in-file prompt nor earlier in the line, 2+ tokens; the prompt is the official prompt + the gold line prefix up to
         that identifier; kept only if the identifier is a clean token span both with and without the cross-file block
         (rb_fix.py's checks; n = 344 for the m-a-p tokenizer).
import : secondary set (not on Sol): the bench_eval target (gold snippet identifier, 2+ tokens) when it occurs in the
         in-file part only on import lines; same prompt construction (official prompt + gold line prefix).
Each item: id, name, text (prompt), ctx_len (cross-file part), gt (rest of the line from the target), ids / first (the
teacher-forced sequence prompt + name and the index of the name's first token), b_text (prompt without the block).
"""
import re

from bench_eval import repobench_items, word_re


def items(tok, which="xfile"):
    for it in repobench_items(tok, "ctx", 2048, ["2k", "4k"]):
        cf, inf, gt = it["text"][:it["ctx_len"]], it["text"][it["ctx_len"]:], it["gt"]
        tgt = None
        if which == "xfile":
            for m in re.finditer(r"[A-Za-z_]\w*", gt):
                w = m.group(0)
                if word_re(w).search(cf) and not word_re(w).search(inf + gt[:m.start()]) and \
                        len(tok(w, add_special_tokens=False).input_ids) >= 2:
                    tgt = (w, m.start()); break
        else:
            w = it["name"]
            code = [l for l in (inf + gt[:it["name_start"]]).split("\n")
                    if not re.match(r"\s*(from|import)\s", l) and not l.lstrip().startswith("#")]
            if w and word_re(w).search(cf) and not word_re(w).search("\n".join(code)) and \
                    len(tok(w, add_special_tokens=False).input_ids) >= 2:
                tgt = (w, it["name_start"])
        if tgt is None:
            continue
        w, s = tgt
        text = cf + inf + gt[:s]
        enc = tok(text + w, return_offsets_mapping=True)
        offs = enc.offset_mapping
        span = [j for j, (a, b) in enumerate(offs) if b > len(text)]
        if len(span) < 2 or offs[span[-1]][1] != len(text) + len(w):
            continue
        encb = tok(inf + gt[:s] + w, return_offsets_mapping=True)
        spb = [j for j, (a, b) in enumerate(encb.offset_mapping) if b > len(inf + gt[:s])]
        if len(spb) < 2 or encb.input_ids[spb[0]:] != enc.input_ids[span[0]:]:
            continue
        yield {"id": it["id"], "name": w, "text": text, "ctx_len": len(cf), "gt": gt[s:], "ids": enc.input_ids,
               "first": span[0], "b_text": inf + gt[:s]}
