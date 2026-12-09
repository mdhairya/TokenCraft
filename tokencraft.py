"""Byte-level BPE with reversible UTF-8 and explicit special token IDs."""
from collections import Counter
from pathlib import Path
import json


def merge(ids, pair, token):
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(token)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


class Tokenizer:
    def __init__(self, merges=(), specials=()):
        self.merges = tuple(tuple(pair) for pair in merges)
        self.specials = tuple(specials)
        if any(not isinstance(s, str) or not s for s in self.specials):
            raise ValueError("Special tokens must be nonempty strings")
        if len(set(self.specials)) != len(self.specials):
            raise ValueError("Special tokens must be unique")
        self.vocab = [bytes([i]) for i in range(256)]
        known = set()
        for pair in self.merges:
            if len(pair) != 2 or any(type(i) is not int or not 0 <= i < len(self.vocab) for i in pair):
                raise ValueError("Invalid merge operands")
            if pair in known:
                raise ValueError("Duplicate merge")
            known.add(pair)
            a, b = pair
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.special_ids = {s: len(self.vocab) + i for i, s in enumerate(self.specials)}

    @classmethod
    def train(cls, documents, max_merges=32, specials=()):
        if type(max_merges) is not int or not 0 <= max_merges <= 4096:
            raise ValueError("max_merges must be an integer from 0 to 4096")
        rows = [list(text.encode("utf-8")) for text in documents]
        rules = []
        for _ in range(max_merges):
            counts = Counter(pair for row in rows for pair in zip(row, row[1:]))
            if not counts or max(counts.values()) < 2:
                break
            pair = min(counts, key=lambda key: (-counts[key], key))
            rows = [merge(row, pair, 256 + len(rules)) for row in rows]
            rules.append(pair)
        return cls(rules, specials)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for token, pair in enumerate(self.merges, 256):
            ids = merge(ids, pair, token)
        return ids

    def decode(self, ids):
        chunks = []
        result = []
        for token in ids:
            if type(token) is not int or not 0 <= token < len(self.vocab) + len(self.specials):
                raise ValueError("Unknown token ID")
            if token < len(self.vocab):
                chunks.append(self.vocab[token])
            else:
                result.append(b"".join(chunks).decode("utf-8"))
                chunks.clear()
                result.append(self.specials[token - len(self.vocab)])
        result.append(b"".join(chunks).decode("utf-8"))
        return "".join(result)

    def save(self, path):
        Path(path).write_text(json.dumps({"version": 1, "merges": self.merges,
                                          "specials": self.specials}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError("Unsupported tokenizer version")
        return cls(data["merges"], data["specials"])


if __name__ == "__main__":
    text = "coffee ☕ coffee ☕ coffee"
    tokenizer = Tokenizer.train([text] * 3)
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    print(f"{len(text.encode('utf-8'))} UTF-8 bytes -> {len(ids)} token IDs")
