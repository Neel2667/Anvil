from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from anvil.client import OpenAICompatibleClient
from anvil.distill import _SFTDataset, generate_examples
from anvil.serve import make_handler


class FakeTokenizer:
    chat_template = None

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = [byte + 2 for byte in text.encode("utf-8")]
        return {"input_ids": ([1] + ids) if add_special_tokens else ids}


class FakeChatTokenizer(FakeTokenizer):
    chat_template = "fake-chat-template"

    def apply_chat_template(self, messages, *, tokenize: bool, add_generation_prompt: bool):
        text = "".join(f"<{message['role']}>{message['content']}" for message in messages)
        if add_generation_prompt:
            text += "<assistant>"
        else:
            text += "</assistant>"
        return self(text, add_special_tokens=True)["input_ids"]


class DistillTests(unittest.TestCase):
    def test_response_only_labels(self) -> None:
        dataset = _SFTDataset(
            [{"prompt": "Question: ", "response": "Answer."}],
            FakeTokenizer(),
            max_length=100,
        )
        row = dataset[0]
        prefix_length = len(FakeTokenizer()("Question: ")["input_ids"])
        self.assertTrue(all(value == -100 for value in row["labels"][:prefix_length]))
        self.assertTrue(any(value != -100 for value in row["labels"][prefix_length:]))

    def test_prompt_response_uses_model_chat_template(self) -> None:
        tokenizer = FakeChatTokenizer()
        dataset = _SFTDataset(
            [{"prompt": "Explain RoPE.", "response": "It encodes position."}],
            tokenizer,
            max_length=200,
        )
        row = dataset[0]
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Explain RoPE."}],
            tokenize=True,
            add_generation_prompt=True,
        )
        self.assertTrue(all(value == -100 for value in row["labels"][: len(prefix)]))
        self.assertTrue(any(value != -100 for value in row["labels"][len(prefix) :]))

    def test_teacher_example_generation_with_env_style_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            prompts = Path(directory) / "prompts.jsonl"
            output = Path(directory) / "pairs.jsonl"
            prompts.write_text(json.dumps({"prompt": "Explain a KV cache."}) + "\n", encoding="utf-8")
            body = json.dumps({"choices": [{"message": {"content": "It stores previous attention keys and values."}}]}).encode()
            captured = {}

            def fake_urlopen(request, timeout):
                captured["url"] = request.full_url
                captured["auth"] = request.get_header("Authorization")
                captured["body"] = json.loads(request.data.decode("utf-8"))
                return io.BytesIO(body)

            with patch("anvil.distill.urlopen", side_effect=fake_urlopen):
                count = generate_examples(
                    prompts,
                    output,
                    teacher_url="https://teacher.example",
                    teacher_model="teacher-test",
                    api_key="test-only-key",
                )
            self.assertEqual(count, 1)
            self.assertEqual(captured["url"], "https://teacher.example/v1/chat/completions")
            self.assertEqual(captured["auth"], "Bearer test-only-key")
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(row["prompt"], "Explain a KV cache.")
            self.assertIn("keys and values", row["response"])


class ServerBridgeTests(unittest.TestCase):
    def test_non_streaming_request_is_proxied(self) -> None:
        class UpstreamHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.server.last_body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                payload = json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "hello from fake model"}}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, fmt: str, *args: object) -> None:
                pass

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
        bridge = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(f"http://127.0.0.1:{upstream.server_address[1]}"),
        )
        threads = [
            threading.Thread(target=upstream.serve_forever, daemon=True),
            threading.Thread(target=bridge.serve_forever, daemon=True),
        ]
        for thread in threads:
            thread.start()
        try:
            messages = [{"role": "user", "content": "hi"}]
            client = OpenAICompatibleClient(
                f"http://127.0.0.1:{bridge.server_address[1]}", "fake", timeout=3
            )
            result = client.complete(messages)
            self.assertEqual(result, "hello from fake model")
            proxied = json.loads(upstream.last_body.decode("utf-8"))
            self.assertEqual(proxied["model"], "fake")
            self.assertEqual(proxied["messages"], messages)
            self.assertFalse(proxied["stream"])
        finally:
            bridge.shutdown()
            upstream.shutdown()
            bridge.server_close()
            upstream.server_close()
            for thread in threads:
                thread.join(timeout=2)

    def test_rejects_non_http_upstream(self) -> None:
        with self.assertRaises(ValueError):
            make_handler("file:///etc/passwd")


if __name__ == "__main__":
    unittest.main()
