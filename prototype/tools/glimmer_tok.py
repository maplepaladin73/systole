#!/usr/bin/env python3
"""The model's tokenizer, from the pack's own `tokenizer/*` sections.

A GPT-2 byte-level BPE with the pre-split pattern the pack records: the merges are a ranked list, the vocab
maps a byte-level alphabet to ids, and nothing else is needed. The alphabet is GPT-2's, so byte `0x20` is
`Ġ` and the first vocab entry is `À` for byte 0.

Enough for a sanity check and for the Blood port that follows; not a claim to handle every pathological
input the way a full implementation would.
"""

import json
import re

# GPT-2's byte-to-unicode table: printable bytes map to themselves, the rest into the 256.. range.
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNI = _bytes_to_unicode()
UNI_TO_BYTE = {v: k for k, v in BYTE_TO_UNI.items()}


class Tokenizer:
    def __init__(self, vocab_json, merges_txt, pre_patterns, special_ids):
        self.vocab = json.loads(vocab_json)          # token string -> id
        self.ranks = {}
        for i, line in enumerate(merges_txt.split("\n")):
            if not line or line.startswith("#version"):
                continue
            parts = line.split(" ")
            if len(parts) == 2:
                self.ranks[(parts[0], parts[1])] = len(self.ranks)
        self.special_ids = special_ids
        self.by_id = {v: k for k, v in self.vocab.items()}
        try:
            import regex as _re
            self.pattern = _re.compile("|".join(pre_patterns))
        except ImportError:                            # a plain approximation, for a sanity check only
            self.pattern = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\s\w]+|\s*[\r\n]+|\s+(?!\S)|\s+|\w+")

    def _bpe(self, piece):
        """One pre-token, already in the byte-level alphabet, merged until no pair has a rank."""
        word = list(piece)
        if not word:
            return []
        while len(word) > 1:
            best, at = None, -1
            for i in range(len(word) - 1):
                r = self.ranks.get((word[i], word[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if at < 0:
                break
            word[at:at + 2] = [word[at] + word[at + 1]]
        out = []
        for sym in word:
            if sym not in self.vocab:
                # A symbol that is not in the vocab cannot be emitted; fall back to its bytes one at a time.
                out.extend(self.vocab[BYTE_TO_UNI[b]] for b in sym.encode("utf-8") if BYTE_TO_UNI[b] in self.vocab)
            else:
                out.append(self.vocab[sym])
        return out

    def encode(self, text):
        ids = []
        for piece in self.pattern.findall(text):
            ids.extend(self._bpe("".join(BYTE_TO_UNI[b] for b in piece.encode("utf-8"))))
        return ids

    def decode(self, ids):
        raw = bytearray()
        for i in ids:
            tok = self.by_id[int(i)]
            for ch in tok:
                if ch in UNI_TO_BYTE:
                    raw.append(UNI_TO_BYTE[ch])
        return raw.decode("utf-8", errors="replace")


def load(pack):
    """A `Tokenizer` from a `Pack` (see `glimmer_ref.Pack`)."""
    info = json.loads(pack.read("tokenizer/tokenizer.json"))
    specials = dict(info.get("special_ids", {}))
    return Tokenizer(
        pack.read("tokenizer/vocab.json"),
        pack.read("tokenizer/merges.txt").decode("utf-8"),
        info.get("pre_patterns", [r"\w+"]),
        specials,
    )
