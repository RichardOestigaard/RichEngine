#!/usr/bin/env python3
# Generates a Markov-table row permutation for a DSpark draft: rows sorted
# by descending token frequency so the walk's hot candidate rows share
# 16KB pages instead of scattering across the whole table. Frequency comes
# from tokenizing a corpus snapshot with the model's own tokenizer; unseen
# tokens keep their relative order in the tail. Output: uint32 little-endian
# row indices, vocab entries, written next to the draft checkpoint as
# markov_perm.bin — the loader picks it up if present (identity otherwise).
#
#   markov_perm_gen.py TOKENIZER_JSON CORPUS_GLOB [CORPUS_GLOB...] OUTPUT
import sys, glob, struct
from collections import Counter
from tokenizers import Tokenizer

def main():
    tok_path, out = sys.argv[1], sys.argv[-1]
    corpus = []
    for pat in sys.argv[2:-1]:
        for f in sorted(glob.glob(pat, recursive=True))[:60]:
            try:
                with open(f, errors="ignore") as fh:
                    corpus.append(fh.read(200_000))
            except OSError:
                pass
    tok = Tokenizer.from_file(tok_path)
    vocab = tok.get_vocab_size()
    freq = Counter()
    for chunk in corpus:
        freq.update(tok.encode(chunk).ids)
    order = sorted(range(vocab), key=lambda t: (-freq.get(t, 0), t))
    # perm[token_id] = physical row after permutation
    perm = [0] * vocab
    for row, token in enumerate(order):
        perm[token] = row
    with open(out, "wb") as fh:
        fh.write(struct.pack(f"<{vocab}I", *perm))
    covered = sum(1 for t in range(vocab) if freq.get(t, 0))
    print(f"{out}: vocab {vocab}, {covered} frequency-covered tokens")

if __name__ == "__main__":
    main()
