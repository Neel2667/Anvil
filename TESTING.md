# Anvil test report

Environment: Python 3.11.2, 2 CPU cores, 3.9 GB RAM, Linux sandbox with no internet except GitHub, PyPI and npm.

## What could and could not be tested live

| Component | Status | Why |
|---|---|---|
| Agent loop, planning, tool dispatch, error recovery | Tested | Real code, real HTTP between processes |
| Model call path (`anvil/llm.py`) | Tested over HTTP | Fake OpenAI-compatible server, not a real model |
| Web search (`web_search`) | Tested against a fake page | DuckDuckGo is unreachable from this sandbox. The fixture HTML mimics DuckDuckGo's markup from memory, not a captured page. **Verify on your PC.** |
| Page reading (`fetch_page`) | Tested against local pages | Real parser, local HTML |
| Code execution (`run_python`) | Tested for real | Runs actual subprocesses |
| Real small model quality (planning, tool choice) | **Not tested** | No model file or Ollama available here |
| Memory on 8 GB with a real model | **Not tested** | Depends on the model; see estimate below |

## Results

`python3 -m unittest discover -s tests -v` → **25 tests, 25 passed**, ~7 s. Also clean under `-W error::ResourceWarning`.

Covered:
- Search: parses results, unwraps DuckDuckGo redirect links, strips tags, decodes entities, honors max results.
- Fetch: removes `script`, `nav`, `footer`; truncates; raises on HTTP 404.
- Python tool: success, runtime error, syntax error, 1 s timeout (returns within 5 s), output truncation.
- JSON parsing from model output: first object wins, braces inside strings, markdown fences, no JSON.
- Full CLI run: plan → search → fetch → Python → final answer, exit 0.
- Search outage: run finishes, reports `[web_search] failed`, no traceback.
- Model server down: clear error message, non-zero exit, no traceback.
- Garbage plan from the model: falls back to one step using the whole task.
- Stuck model: stops after `max_actions` (6) actions per step; no infinite loop.
- Unknown tool name and missing arguments: reported and recovered.

## Bugs found and fixed during testing

1. **JSON extraction grabbed too much.** The old regex took everything from the first `{` to the last `}`, so a reply with two objects failed. It now returns the first complete object.
2. **Bad plan crashed the run.** A non-JSON or wrong-shape plan raised an exception. It now falls back to a single step.
3. **Model server down produced a traceback.** It now prints the URL and a hint to start the server.

## Manual run (fake services)

```
[plan] How many people live in Nagpur and what is 10 percent of that?
[step 1] search for the population of Nagpur
[step 2] use python to compute 10 percent of that population
  [web_search] ok
  [fetch_page] ok
  [run_python] ok
Nagpur has about 2.9 million people, so 10 percent is about 290,000.
exit code: 0 | wall time: 0.10 s | model requests: 7 | peak RSS (agent process): ~23 MB
```

The 23 MB is the agent alone. The model is the real memory cost: on 8 GB with no GPU, a 3B model at Q4 (~2 GB) plus the OS (~3 GB) fits. Expect roughly 5–12 tokens/s on a typical CPU, so each brain call takes seconds. A 2-step task with about 7 calls could take a minute or more. Measure this on your PC.

## How to test on your PC (the part only you can run)

1. `ollama pull qwen2.5:3b` and `ollama serve`.
2. `python3 -m anvil "What is the population of Nagpur, and what is 10 percent of it? Use python to compute it."`
3. Send me the full output. The key things to check:
   - Does the plan look sensible?
   - Does `[web_search] ok` appear, or does it fail with a real search error?
   - Does it finish within the 6-action limit, or end with `unfinished:`?
4. Try a coding task: `python3 -m anvil "Write a python function is_prime(n) and test it on 1 to 20"`.

## Known limits

- The planner depends on the model producing JSON. Small models sometimes don't; the agent recovers, but plans may be weak.
- DuckDuckGo's HTML page can change or rate-limit. If search breaks, `web_search` in `anvil/tools.py` is the one place to fix.
- `run_python` is a separate process with a timeout, not a security sandbox. Don't point it at untrusted tasks on a machine with sensitive files.
