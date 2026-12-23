"""Brain interface: talks to any OpenAI-compatible local server.

Works with Ollama (http://localhost:11434/v1), llama.cpp server, or LM Studio.
A small model (1.5B-3B) is enough: the brain plans and decides, the web
supplies the knowledge.
"""
import json
import urllib.request


class Brain:
    def __init__(self, base_url="http://localhost:11434/v1", model="qwen2.5:3b", timeout=300):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, messages, temperature=0.2):
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        return data["choices"][0]["message"]["content"]
