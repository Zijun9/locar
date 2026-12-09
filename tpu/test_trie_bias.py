"""Checks for trie_bias.py (CPU).
1. Rule on hand-made logits with the real tokenizer: start bonus only when the argmax starts an identifier, path
   continuation, end tokens allowed only for a complete identifier, hard mask keeps keywords.
2. generate_batch with the trie pick: lam = 0 gives the plain tokens; hard mode writes only trie identifiers
   (prompt identifiers, keywords, builtins) in the generated text.
  PJRT_DEVICE=CPU python tpu/test_trie_bias.py --model gdn --n 4 --threads 8
"""
import argparse
import sys

import torch

import bench_eval
import static_gen
import tf_eval
import trie_bias as TB
from test_static_gen import MODELS


def unit(tok):
    vi = TB.VocabIndex(tok)
    tr = TB.ItemTrie(vi, "import os\nclass Generator:\n    def gen_begin_reuse(self, settings): pass\nx = Generator(")
    V = len(tok)
    one = lambda s: tok.convert_tokens_to_ids(s)
    bad = 0

    def check(name, cond):
        nonlocal bad
        bad += not cond
        print(f"{'ok  ' if cond else 'FAIL'} {name}")
    # f empty, argmax is "(" (not an identifier start): unchanged even with a big bonus
    row = torch.zeros(V); row[one("(")] = 5.0
    check("no bonus when the model does not start an identifier", tr.choose(row, " ", 100.0, False) == one("("))
    # f empty, argmax starts an unknown identifier "foo": the bonus moves it to a trie start ("▁gen" is a prefix)
    row = torch.zeros(V); row[one("▁foo")] = 3.0; row[one("▁gen")] = 2.0
    check("start bonus picks a trie identifier", tr.choose(row, " ", 2.0, False) == one("▁gen"))
    check("small bonus keeps the model's choice", tr.choose(row, " ", 0.5, False) == one("▁foo"))
    check("lam 0 = argmax", tr.choose(row, " ", 0.0, False) == one("▁foo"))
    # inside "gen": "_" continues gen_begin_reuse; "(" ends it but "gen" is not a complete identifier
    row = torch.zeros(V); row[one("(")] = 3.0; row[one("_")] = 2.0
    check("continuation over an end token for an incomplete identifier", tr.choose(row, " gen", 2.0, False) == one("_"))
    check("hard: forced continuation", tr.choose(row, " gen", 0.0, True) == one("_"))
    # complete identifier "Generator": "(" is an end token and gets the same bonus as continuations
    row = torch.zeros(V); row[one("(")] = 3.0; row[one("_")] = 2.0
    check("end token kept after a complete identifier", tr.choose(row, " Generator", 5.0, False) == one("("))
    # hard: keyword "return" stays writable at an identifier start
    row = torch.zeros(V); row[one("▁return")] = 3.0
    check("hard keeps keywords", tr.choose(row, "\n    ", 0.0, True) == one("▁return"))
    # hard: unknown identifier start is replaced by a trie start
    row = torch.zeros(V); row[one("▁foo")] = 3.0; row[one("▁x")] = 1.0
    check("hard replaces an unknown identifier", tr.choose(row, " ", 0.0, True) != one("▁foo"))
    # off-path fragment: no change
    row = torch.zeros(V); row[one("bar")] = 3.0
    check("off-path fragment unchanged", tr.choose(row, " zzz", 100.0, False) == one("bar"))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gdn")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tf_eval.env_paths("python")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS.get(a.model, a.model))
    bad = unit(tok)
    model = AutoModelForCausalLM.from_pretrained(MODELS.get(a.model, a.model), torch_dtype=torch.float32).eval()
    stop = bench_eval.stop_fn_factory(tok, "cceval")
    items = [it for _, it in zip(range(a.n), bench_eval.cceval_items(tok, "ctx", 1024, "rg1_bm25"))]
    ids = [tok(it["text"]).input_ids for it in items]
    bucket = -(-max(map(len, ids)) // 128) * 128
    vi = TB.VocabIndex(tok)
    trs = [TB.ItemTrie(vi, tok.decode(x, skip_special_tokens=True)) for x in ids]
    plain = static_gen.generate_batch(model, ids, stop, 30, bucket=bucket, eos_id=tok.eos_token_id)
    for lam, hard in ((0.0, False), (4.0, False), (0.0, True)):
        pick = lambda rows, new: [trs[b].choose(rows[b], vi.text(new[b]), lam, hard) for b in range(len(trs))]
        out = static_gen.generate_batch(model, ids, stop, 30, bucket=bucket, eos_id=tok.eos_token_id, pick=pick)
        same = sum(x == y for x, y in zip(out, plain))
        msg = f"lam={lam} hard={hard}: same tokens as plain {same}/{len(ids)}"
        if lam == 0 and not hard:
            ok = same == len(ids)
        elif hard:
            # every identifier that starts inside the generated text is a trie word
            outside = []
            for b, new in enumerate(out):
                g = vi.text(new)
                for m in TB.ID_RE.finditer(g):
                    if m.start() == 0 and TB.TAIL_RE.search(trs[b].tail):
                        continue        # continues the prompt's last identifier
                    if m.group(0) not in trs[b].W[True] and not m.group(0)[0].isdigit():
                        outside.append(m.group(0))
            ok = not outside
            msg += f"; identifiers outside the trie: {outside[:5]}"
        else:
            ok = True
        for b in range(len(ids)):
            msg += f"\n    plain {tok.decode(plain[b])!r}\n    trie  {tok.decode(out[b])!r}"
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {msg}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
