"""Table 3, third version: look-alikes share only the target's first token and none of the remaining tokens.

v2 (build_sim2.py) kept words of the target (parse_raw_config for parse_config), so linear models could piece the
answer together. Here every look-alike = target's first word + 1-2 new words, and is kept only if, under the m-a-p
tokenizer, it starts with the same first token and shares no token with the rest of the target.
Same 16-def prompts, 1 or 3 defs renamed. Output: /scratch/$USER/cs239/data/sim3.jsonl
"""
import os

import json
import random
import re

from transformers import AutoTokenizer

from build_data import TAIL_WORDS, split_words, word_re

DATA = os.path.expandvars("/scratch/$USER") + "/cs239/data/controlled.jsonl"
OUT = os.path.expandvars("/scratch/$USER") + "/cs239/data/sim3.jsonl"
WORDS = TAIL_WORDS + ["raw", "base", "local", "default", "temp", "main", "full", "inner", "batch", "graph",
                      "node", "score", "image", "text", "file", "user", "task", "event", "query", "route"]


def main():
    tok = AutoTokenizer.from_pretrained("m-a-p/transformer_1.3B_baseline")
    kept = skipped = 0
    with open(OUT, "w") as fout:
        for l in open(DATA):
            r = json.loads(l)
            name, p = r["name"], r["prompts"]
            style, words = split_words(name)
            t = tok(name, add_special_tokens=False).input_ids
            rest = set(t[1:])
            rng = random.Random(f"sim3-{r['id']}")
            looks, tries = [], 0
            while len(looks) < 3 and tries < 400 and len(words) >= 2:
                tries += 1
                k = rng.choice([1, 2])
                new = rng.sample(WORDS, k)
                if style == "snake":
                    la = words[0] + "_" + "_".join(new)
                else:
                    la = words[0] + "".join(w.capitalize() for w in new)
                lt = tok(la, add_special_tokens=False).input_ids
                if lt[0] != t[0] or set(lt[1:]) & rest or la in looks or la in r["distractor_names"] or la == name:
                    continue
                looks.append(la)
            infile = p["nodef0"]
            tgt = p["def0"][: len(p["def0"]) - len(infile)]
            mid = p["nodef16"][: len(p["nodef16"]) - len(infile)]
            blocks = [b for b in re.split(r"(?m)^(?=# Path: )", mid) if b]
            if len(looks) < 3 or len(blocks) != 16:
                skipped += 1
                continue
            pos = rng.sample(range(16), 3)
            prompts, ok = {}, True
            for n_sim in (1, 3):
                bl = list(blocks)
                for li, q in enumerate(pos[:n_sim]):
                    ident = r["distractor_names"][q]
                    ok &= bool(word_re(ident).search(bl[q]))
                    bl[q] = word_re(ident).sub(looks[li], bl[q])
                m = "".join(bl)
                prompts[f"sim{n_sim}"] = tgt + m + infile
                prompts[f"nodef_sim{n_sim}"] = m + infile
            prompts["def16"], prompts["nodef16"] = p["def16"], p["nodef16"]  # same-run reference, all ids covered
            if not ok:
                skipped += 1
                continue
            fout.write(json.dumps({"id": r["id"], "repo": r["repo"], "name": name, "sim_names": {"1": looks[:1], "3": looks},
                                   "distractor_names": r["distractor_names"], "prompts": prompts}) + "\n")
            kept += 1
    print("kept", kept, "skipped", skipped)


if __name__ == "__main__":
    main()
