"""End-to-end tests: real CLI, real HTTP, real parsing. Only the services are local fakes."""
import json
import os
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from anvil import tools  # noqa: E402
from anvil.agent import Agent, extract_json  # noqa: E402
from anvil.llm import Brain  # noqa: E402
from fakes import FakeLLM, FakeWeb, scripted_policy  # noqa: E402

CLOSED_PORT = 1  # nothing listens on port 1: connection refused


def run_cli(task, llm_url, search_url, timeout=60):
    env = dict(os.environ, ANVIL_SEARCH_URL=search_url, PYTHONPATH=ROOT)
    start = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "anvil", task, "--url", llm_url, "--model", "fake"],
        capture_output=True, text=True, env=env, timeout=timeout, cwd=ROOT,
    )
    return proc, time.time() - start


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.web = FakeWeb()
        tools.SEARCH_URL = cls.web.base + "/html/"

    @classmethod
    def tearDownClass(cls):
        cls.web.close()

    def test_search_parses_results_and_unwraps_redirects(self):
        results = tools.web_search("nagpur")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["title"], "Nagpur - Wikipedia")
        self.assertEqual(results[0]["url"], self.web.base + "/article")
        self.assertIn("third largest city in Maharashtra", results[0]["snippet"])
        self.assertNotIn("<b>", results[0]["snippet"])
        self.assertIn("Nagpur & nearby", results[1]["snippet"])  # &amp; decoded

    def test_search_respects_max_results(self):
        self.assertEqual(len(tools.web_search("nagpur", max_results=1)), 1)

    def test_fetch_strips_script_nav_footer(self):
        text = tools.fetch_page(self.web.base + "/article")
        self.assertIn("2.9 million", text)
        for junk in ("tracking", "Home | About", "Copyright"):
            self.assertNotIn(junk, text)

    def test_fetch_truncates(self):
        self.assertLessEqual(len(tools.fetch_page(self.web.base + "/article", max_chars=20)), 20)

    def test_fetch_404_raises(self):
        with self.assertRaises(urllib.error.HTTPError):
            tools.fetch_page(self.web.base + "/missing")

    def test_run_python_success_and_error(self):
        self.assertIn("290000", tools.run_python("print(2900000 * 0.1)").replace(".0", ""))
        out = tools.run_python("print(1/0)")
        self.assertIn("exit=1", out)
        self.assertIn("ZeroDivisionError", out)

    def test_run_python_syntax_error(self):
        self.assertIn("SyntaxError", tools.run_python("def ("))

    def test_run_python_timeout(self):
        start = time.time()
        self.assertIn("timed out", tools.run_python("while True: pass", timeout=1))
        self.assertLess(time.time() - start, 5)

    def test_run_python_output_truncated(self):
        out = tools.run_python("print('x' * 10000)")
        self.assertLessEqual(len(out), tools.MAX_CHARS + 20)


class ParserTests(unittest.TestCase):
    def test_first_object_wins_when_model_returns_two(self):
        self.assertEqual(extract_json('{"a": 1} then {"b": 2}'), {"a": 1})

    def test_braces_inside_strings(self):
        self.assertEqual(extract_json('x {"code": "if x: {}"} y'), {"code": "if x: {}"})

    def test_markdown_fenced_json(self):
        self.assertEqual(extract_json('```json\n{"tool": "finish"}\n```')["tool"], "finish")

    def test_no_json_raises(self):
        with self.assertRaises(ValueError):
            extract_json("plain text")


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.web = FakeWeb()

    @classmethod
    def tearDownClass(cls):
        cls.web.close()

    def setUp(self):
        self.llm = FakeLLM(lambda m: scripted_policy(m, self.web.base))

    def tearDown(self):
        self.llm.close()

    def test_full_run_plan_search_fetch_python_finish(self):
        proc, elapsed = run_cli(
            "How many people live in Nagpur and what is 10 percent of that?",
            self.llm.url, self.web.base + "/html/")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[plan]", proc.stdout)
        self.assertIn("[step 1] search for the population of Nagpur", proc.stdout)
        self.assertIn("[web_search] ok", proc.stdout)
        self.assertIn("[fetch_page] ok", proc.stdout)
        self.assertIn("[run_python] ok", proc.stdout)
        self.assertIn("290,000", proc.stdout)  # final answer printed last
        self.assertLess(elapsed, 30)
        # Every request the brain received must be valid chat format
        for req in self.llm.calls:
            self.assertEqual(req["model"], "fake")
            self.assertEqual(req["messages"][0]["role"], "user")

    def test_search_outage_does_not_crash(self):
        """Search engine down: the run must still finish and report the failure."""
        proc, _ = run_cli("Find the population of Nagpur", self.llm.url,
                          f"http://127.0.0.1:{CLOSED_PORT}/html/")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[web_search] failed", proc.stdout)
        self.assertNotIn("Traceback", proc.stderr)

    def test_model_server_down_gives_clear_error(self):
        proc, _ = run_cli("anything", f"http://127.0.0.1:{CLOSED_PORT}/v1",
                          self.web.base + "/html/")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Could not reach the model server", proc.stderr)

    def test_garbage_plan_falls_back_to_single_step(self):
        llm = FakeLLM(lambda m: "I refuse to plan." if "Break the user's task" in m[-1]["content"]
                      else scripted_policy(m, self.web.base))
        try:
            proc, _ = run_cli("Find the population of Nagpur", llm.url, self.web.base + "/html/")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("[step 1] Find the population of Nagpur", proc.stdout)
        finally:
            llm.close()

    def test_stuck_model_is_bounded_by_max_actions(self):
        """A model that never finishes must not loop forever."""
        stuck = FakeLLM(lambda m: (
            '{"steps": ["loop forever"]}' if "Break the user's task" in m[-1]["content"]
            else '{"tool": "run_python", "args": {"code": "print(1)"}}'
            if "Current step:" in m[-1]["content"] else "Done."))
        try:
            proc, _ = run_cli("loop", stuck.url, self.web.base + "/html/")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            action_calls = [c for c in stuck.calls if "Current step:" in c["messages"][-1]["content"]]
            self.assertEqual(len(action_calls), 6)  # max_actions default
        finally:
            stuck.close()


class AgentUnitTests(unittest.TestCase):
    def test_unknown_tool_is_reported_and_recovered(self):
        replies = iter([
            '{"steps": ["s"]}',
            '{"tool": "delete_everything", "args": {}}',
            '{"tool": "finish", "args": {"answer": "ok"}}',
            "summary",
        ])
        logs = []
        out = Agent(type("B", (), {"chat": lambda self, m, temperature=0.2: next(replies)})(),
                    log=logs.append).run("t")
        self.assertEqual(out, "summary")

    def test_missing_args_are_caught(self):
        replies = iter([
            '{"steps": ["s"]}',
            '{"tool": "web_search", "args": {}}',   # missing "query"
            '{"tool": "finish", "args": {"answer": "ok"}}',
            "summary",
        ])
        logs = []
        Agent(type("B", (), {"chat": lambda self, m, temperature=0.2: next(replies)})(),
              log=logs.append).run("t")
        self.assertTrue(any("failed" in l for l in logs))


if __name__ == "__main__":
    unittest.main()
