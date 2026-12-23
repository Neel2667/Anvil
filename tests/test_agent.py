"""Offline tests: a scripted fake brain drives the loop, no model or network needed."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from anvil import tools  # noqa: E402
from anvil.agent import Agent, extract_json  # noqa: E402


class FakeBrain:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, temperature=0.2):
        return self.replies.pop(0)


class AgentTests(unittest.TestCase):
    def test_extract_json_handles_surrounding_text(self):
        self.assertEqual(extract_json('Sure! {"a": 1} done'), {"a": 1})

    def test_plan_act_finish(self):
        brain = FakeBrain([
            '{"steps": ["compute 2+2"]}',                           # plan
            '{"tool": "run_python", "args": {"code": "print(2+2)"}}',  # act
            '{"tool": "finish", "args": {"answer": "4"}}',          # act (step done)
            "The answer is 4.",                                     # summary
        ])
        logs = []
        out = Agent(brain, log=logs.append).run("what is 2+2")
        self.assertEqual(out, "The answer is 4.")
        self.assertTrue(any("[run_python] ok" in l for l in logs))

    def test_recovers_from_bad_json(self):
        brain = FakeBrain([
            '{"steps": ["step"]}',
            "not json at all",
            '{"tool": "finish", "args": {"answer": "ok"}}',
            "done",
        ])
        self.assertEqual(Agent(brain, log=lambda _: None).run("t"), "done")

    def test_run_python_timeout(self):
        self.assertIn("timed out", tools.run_python("while True: pass", timeout=1))

    def test_fetch_page_strips_scripts(self):
        parser = tools._TextExtractor()
        parser.feed("<html><script>x=1</script><p>Hello <b>world</b></p></html>")
        self.assertEqual(" ".join(parser.parts), "Hello world")


if __name__ == "__main__":
    unittest.main()
