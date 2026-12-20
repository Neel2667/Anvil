from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from anvil.agent import UnsafeExpression, _parse_call, run_agent, safe_calculate
from anvil.config import get_config, preset_names
from anvil.eval import EvalCase, is_correct, load_cases
from anvil.quantize import estimate_memory
from anvil.rag import Document, TFIDFIndex, chunk_text
from anvil.tiny import train_demo
from anvil.tokenizer import BPETokenizer


class ConfigTests(unittest.TestCase):
    def test_presets_and_parameter_estimates(self) -> None:
        self.assertEqual(set(preset_names()), {"tiny", "debug", "anvil-4b", "anvil-9b"})
        self.assertLess(get_config("tiny").parameter_count(), get_config("debug").parameter_count())
        self.assertGreater(get_config("anvil-4b").parameter_count(), 3_000_000_000)
        self.assertGreater(get_config("anvil-9b").parameter_count(), get_config("anvil-4b").parameter_count())

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            get_config("not-a-model")


class TokenizerTests(unittest.TestCase):
    def test_byte_bpe_round_trip_unicode(self) -> None:
        corpus = "hello hello\nAnvil learns bytes: नमस्ते!\n" * 8
        tokenizer = BPETokenizer.train(corpus, vocab_size=300)
        self.assertGreater(tokenizer.vocab_size, 256)
        ids = tokenizer.encode("Anvil learns: नमस्ते 🌍")
        self.assertEqual(tokenizer.decode(ids), "Anvil learns: नमस्ते 🌍")

    def test_save_load(self) -> None:
        tokenizer = BPETokenizer.train("abababab abab\n" * 4, vocab_size=280)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            loaded = BPETokenizer.load(path)
            self.assertEqual(loaded.encode("abab"), tokenizer.encode("abab"))
            self.assertEqual(loaded.decode(loaded.encode("abab")), "abab")


class MemoryTests(unittest.TestCase):
    def test_kv_cache_scales_with_context(self) -> None:
        config = get_config("anvil-4b")
        short = estimate_memory(
            config.parameter_count(), context_tokens=8_192, num_layers=config.num_layers,
            num_kv_heads=config.num_key_value_heads, head_dim=config.head_dim,
        )
        long = estimate_memory(
            config.parameter_count(), context_tokens=32_768, num_layers=config.num_layers,
            num_kv_heads=config.num_key_value_heads, head_dim=config.head_dim,
        )
        self.assertAlmostEqual(long["kv_cache_gib"], short["kv_cache_gib"] * 4)
        self.assertEqual(long["weights_gib"], short["weights_gib"])

    def test_rejects_invalid_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            estimate_memory(0)


class RagTests(unittest.TestCase):
    def test_retrieval_and_round_trip(self) -> None:
        index = TFIDFIndex(
            [
                Document("Rotary embeddings encode position in attention queries and keys.", "rope.md"),
                Document("A database index speeds up lookups for rows.", "db.md"),
            ]
        )
        results = index.search("attention rotary position", top_k=1)
        self.assertEqual(results[0].document.source, "rope.md")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            index.save(path)
            loaded = TFIDFIndex.load(path)
            self.assertEqual(loaded.search("database rows", top_k=1)[0].document.source, "db.md")

    def test_chunking_keeps_all_text(self) -> None:
        text = "A" * 100 + "\n" + "B" * 100 + "\n" + "C" * 100
        chunks = chunk_text(text, chunk_chars=120, overlap_chars=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))


class AgentTests(unittest.TestCase):
    def test_safe_calculator(self) -> None:
        self.assertEqual(safe_calculate("2 + 3 * (4 - 1)"), 11)
        for expression in ("__import__('os').system('id')", "2 ** 99", "True + 1"):
            with self.subTest(expression=expression), self.assertRaises(UnsafeExpression):
                safe_calculate(expression)

    def test_json_tool_loop(self) -> None:
        outputs = iter(
            [
                '{"tool":"calculator","arguments":{"expression":"19 * 23"}}',
                '{"final":"The answer is 437."}',
            ]
        )
        result = run_agent("What is 19 times 23?", lambda messages: next(outputs))
        self.assertEqual(result, "The answer is 437.")

    def test_parser_only_accepts_json_object(self) -> None:
        self.assertEqual(_parse_call('{"final":"ok"}'), {"final": "ok"})
        self.assertIsNone(_parse_call("Here is the answer: 4"))


class EvalTests(unittest.TestCase):
    def test_normalized_scoring(self) -> None:
        case = EvalCase("prompt", None, "The answer is 42.")
        self.assertTrue(is_correct("THE ANSWER IS 42", case))
        self.assertFalse(is_correct("42", case))
        self.assertTrue(is_correct("It is 42 exactly", EvalCase("p", None, "42", True)))
        self.assertFalse(is_correct("The answer is 142", EvalCase("p", None, "42", True)))
        self.assertTrue(is_correct("Pi is approximately 3.14.", EvalCase("p", None, "3.14", True)))

    def test_load_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            path.write_text(json.dumps({"prompt": "2+2", "expected": "4"}) + "\n", encoding="utf-8")
            cases = load_cases(path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].prompt, "2+2")


class TinyDemoTests(unittest.TestCase):
    def test_tiny_demo_runs_deterministically(self) -> None:
        first = train_demo(steps=8, seed=11)
        second = train_demo(steps=8, seed=11)
        self.assertEqual(first, second)
        self.assertGreater(first[0], 0)
        self.assertTrue(first[1].startswith("A"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed")
class ModelTests(unittest.TestCase):
    def test_forward_shapes_and_loss(self) -> None:
        import torch

        from anvil.model import AnvilLM

        model = AnvilLM(get_config("tiny"))
        input_ids = torch.randint(0, 256, (2, 16))
        result = model(input_ids, labels=input_ids)
        self.assertEqual(tuple(result["logits"].shape), (2, 16, 256))
        self.assertTrue(torch.isfinite(result["loss"]))


if __name__ == "__main__":
    unittest.main()
