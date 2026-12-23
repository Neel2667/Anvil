"""The agent loop: plan -> act with tools -> observe -> ask the web when stuck."""
import json
import re

from .tools import TOOLS, TOOL_HELP

PLAN_PROMPT = """Break the user's task into at most {max_steps} small, concrete steps.
Reply with JSON only: {{"steps": ["step 1", "step 2", ...]}}"""

ACT_PROMPT = """You are a careful assistant solving one step of a larger task.
Tools you may call (reply with ONE JSON object: {{"tool": name, "args": {{...}}}}):
{tools}
Use web_search and fetch_page to find facts you do not know. Use run_python to test code.
Overall task: {task}
Completed so far: {done}
Current step: {step}
Notes from the previous action: {last}"""

HELP_PROMPT = """The step below is stuck. Write one short web search query that would help solve it.
Reply with JSON only: {{"query": "..."}}
Step: {step}
Last error: {error}"""


def extract_json(text):
    """Return the first complete JSON object in a model reply."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"no JSON object in reply: {text[:200]!r}")


class Agent:
    def __init__(self, brain, max_steps=8, max_actions=6, log=print):
        self.brain = brain
        self.max_steps = max_steps
        self.max_actions = max_actions
        self.log = log

    def plan(self, task):
        reply = self.brain.chat([
            {"role": "user", "content": PLAN_PROMPT.format(max_steps=self.max_steps) + "\n\nTask: " + task},
        ])
        try:
            steps = extract_json(reply).get("steps", [])
        except (ValueError, json.JSONDecodeError, AttributeError):
            steps = []  # bad plan: fall back to treating the whole task as one step
        steps = [str(s) for s in steps if str(s).strip()] if isinstance(steps, list) else []
        return steps[: self.max_steps] or [task]

    def run(self, task):
        self.log(f"[plan] {task}")
        steps = self.plan(task)
        for i, s in enumerate(steps, 1):
            self.log(f"[step {i}] {s}")
        done = []
        for step in steps:
            result = self.solve_step(task, step, done)
            done.append(f"{step} -> {result}")
        return self.summarize(task, done)

    def solve_step(self, task, step, done):
        last = "none"
        errors = 0
        for _ in range(self.max_actions):
            prompt = ACT_PROMPT.format(
                tools=TOOL_HELP, task=task, done=done or "nothing yet", step=step, last=last
            )
            try:
                action = extract_json(self.brain.chat([{"role": "user", "content": prompt}]))
            except (ValueError, json.JSONDecodeError) as e:
                errors += 1
                last = f"your reply was not valid JSON ({e})"
                continue
            name = action.get("tool")
            args = action.get("args", {})
            if name == "finish":
                return args.get("answer", "")
            if name not in TOOLS:
                last = f"unknown tool {name!r}"
                errors += 1
            else:
                try:
                    out = TOOLS[name](args)
                    last = json.dumps(out, ensure_ascii=False)[:2000]
                    self.log(f"  [{name}] ok")
                except Exception as e:  # network or tool failure
                    errors += 1
                    last = f"error: {e}"
                    self.log(f"  [{name}] failed: {e}")
            if errors >= 2:
                last = self.ask_for_help(step, last) or last
                errors = 0
        return f"unfinished: {last[:300]}"

    def ask_for_help(self, step, error):
        """When stuck, search the web for a hint and feed the results back."""
        from .tools import web_search
        try:
            query = extract_json(self.brain.chat([
                {"role": "user", "content": HELP_PROMPT.format(step=step, error=error)}
            ])).get("query", step)
            results = web_search(query, max_results=3)
            self.log(f"  [help] searched: {query}")
            return "web help: " + json.dumps(results, ensure_ascii=False)[:1500]
        except Exception as e:
            return f"help search failed: {e}"

    def summarize(self, task, done):
        reply = self.brain.chat([{"role": "user", "content": (
            f"Task: {task}\nStep results:\n" + "\n".join(done) +
            "\nWrite the final answer for the user in a few sentences."
        )}])
        return reply
