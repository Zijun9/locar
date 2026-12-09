"""Identifier-trie logit bonus for greedy decoding (gold-free; tf_eval --trie_lam / --trie_hard).

Trie: every identifier in the prompt (cross-file block and in-file part); a token matches a trie path in both BPE
forms (with and without the leading-space marker). Let f be the identifier fragment at the end of prompt + generated
text (the generated tokens since the last identifier boundary).
  f empty:  if the unbiased argmax token starts an identifier, add lam to every token that starts a trie path
            (the bonus picks which identifier, it does not decide whether one is written).
  f on a trie path:  add lam to every token that continues f along a path, and, if f is a complete trie identifier,
            to every token that ends the identifier (first character not an identifier character).
  otherwise no change.
Hard setting: the same rule as a mask instead of a bonus, over prompt identifiers plus Python keywords and builtins
(so keywords stay writable); an empty candidate set leaves the step unchanged.
Soft bonus words exclude Python keywords. lam = 0 (soft) gives the plain argmax.
"""
import builtins
import keyword
import re

import torch

ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
TAIL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")
START_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)$")
CONT_RE = re.compile(r"^[A-Za-z0-9_]+$")
IDCH = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
KW = set(keyword.kwlist) | set(getattr(keyword, "softkwlist", []))
EXTRA = KW | {n for n in dir(builtins) if not n.startswith("__")}


class VocabIndex:
    def __init__(self, tok):
        n = len(tok)
        special = set(tok.all_special_tokens)
        txt = []
        for p in tok.convert_ids_to_tokens(list(range(n))):
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", p)
            if m:
                c = int(m.group(1), 16)
                txt.append(chr(c) if c < 128 else "\x00")
            elif p in special:
                txt.append("\x00")
            else:
                txt.append(p.replace("▁", " "))
        self.n, self.txt = n, txt
        self.start, self.cont = {}, {}
        term = []
        for i, t in enumerate(txt):
            m = START_RE.match(t)
            if m:
                self.start.setdefault(m.group(1), []).append(i)
            if CONT_RE.match(t):
                self.cont.setdefault(t, []).append(i)
            if not t or t[0] not in IDCH:
                term.append(i)
        self.term = torch.tensor(term)
        self.is_start = torch.zeros(n, dtype=torch.bool)
        for ids in self.start.values():
            self.is_start[ids] = True

    def text(self, ids):
        return "".join(self.txt[t] if t < self.n else "\x00" for t in ids)


def _prefixes(words):
    return {w[:k] for w in words for k in range(1, len(w) + 1)}


class ItemTrie:
    def __init__(self, vi, prompt_text, tail=80):
        self.vi = vi
        wb = set(ID_RE.findall(prompt_text)) - KW
        self.W = {False: wb, True: wb | EXTRA}
        self.P = {h: _prefixes(w) for h, w in self.W.items()}
        self.S = {h: torch.tensor(sorted({i for p in self.P[h] for i in vi.start.get(p, ())}), dtype=torch.long)
                  for h in (False, True)}
        self.tail = prompt_text[-tail:]
        self._cont = {}

    def cont_ids(self, f, hard):
        key = (f, hard)
        if key not in self._cont:
            ids = set()
            for w in self.W[hard]:
                if len(w) > len(f) and w.startswith(f):
                    for k in range(len(f) + 1, len(w) + 1):
                        ids.update(self.vi.cont.get(w[len(f):k], ()))
            self._cont[key] = torch.tensor(sorted(ids), dtype=torch.long)
        return self._cont[key]

    def choose(self, row, text, lam, hard, use_tail=True):
        """row: next-token logits [V] (cpu); text: generated text so far (or the context text when teacher-forced
        with use_tail=False). Returns the chosen token id."""
        top = int(row.argmax())
        m = TAIL_RE.search((self.tail if use_tail else "") + text)
        f = m.group(0) if m else ""
        if not f:
            if not (top < self.vi.n and bool(self.vi.is_start[top])):
                return top
            ids = self.S[hard]
            if len(ids) == 0:
                return top
            if hard:
                return int(ids[row[ids].argmax()])
            r = row.clone(); r[ids] += lam
            return int(r.argmax())
        if f not in self.P[hard]:
            return top
        ids = self.cont_ids(f, hard)
        if f in self.W[hard]:
            ids = torch.cat([ids, self.vi.term])
        if len(ids) == 0:
            return top
        if hard:
            return int(ids[row[ids].argmax()])
        r = row.clone(); r[ids] += lam
        return int(r.argmax())
