import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from tokencraft import Tokenizer


class TokenizerTests(unittest.TestCase):
    def test_round_trip_and_compression(self):
        text = "banana ☕ banana ☕"
        tokenizer = Tokenizer.train([text] * 3)
        self.assertLess(len(tokenizer.encode(text)), len(text.encode()))
        for example in (text, "", "未見🙂", "e\u0301", "\x00"):
            self.assertEqual(tokenizer.decode(tokenizer.encode(example)), example)

    def test_deterministic_tie(self):
        tokenizer = Tokenizer.train(["abab", "cdcd"], 1)
        self.assertEqual(tokenizer.merges, ((97, 98),))

    def test_explicit_special_and_persistence(self):
        tokenizer = Tokenizer.train(["abcabc"], specials=["<end>"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.json"
            tokenizer.save(path)
            loaded = Tokenizer.load(path)
        self.assertEqual(loaded.decode(loaded.encode("abc") + [loaded.special_ids["<end>"]]), "abc<end>")
        self.assertNotIn(loaded.special_ids["<end>"], loaded.encode("<end>"))
        with self.assertRaises(ValueError):
            loaded.decode([-1])
