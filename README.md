# TokenCraft

Byte-level BPE from scratch. Training counts adjacent byte pairs within each document, chooses the most frequent pair with a stable tie-break, and learns non-overlapping merges. All UTF-8 bytes remain representable, including unseen characters. Special IDs are inserted explicitly by callers.

Use Python 3.11+ with no third-party dependencies.

```sh
python tokencraft.py
python -m unittest discover -v
```

`tokencraft.py` contains the tokenizer, versioned JSON persistence, and a compression example. `test_tokencraft.py` checks deterministic merges, Unicode round trips, special IDs, and persistence.

The demo measures token count, not serialized size. Training rescans the corpus for each merge, so this implementation is intended for small experiments.
