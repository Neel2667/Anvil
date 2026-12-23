"""Local stand-ins for the three external services Anvil talks to.

- FakeLLM:    OpenAI-compatible /v1/chat/completions with scripted behaviour
- FakeWeb:    a search page in DuckDuckGo's HTML shape, plus article pages
Both run on 127.0.0.1 with random ports so tests need no internet.
"""
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SEARCH_HTML = """<html><body>
<div class="result"><h2><a rel="nofollow" class="result__a"
 href="//duckduckgo.com/l/?uddg={u1}&amp;rut=abc">Nagpur - Wikipedia</a></h2>
 <a class="result__snippet" href="x">Nagpur is the <b>third</b> largest city in Maharashtra.</a></div>
<div class="result"><h2><a rel="nofollow" class="result__a"
 href="//duckduckgo.com/l/?uddg={u2}&amp;rut=def">Nagpur travel guide</a></h2>
 <a class="result__snippet" href="y">Plan your visit to Nagpur &amp; nearby areas.</a></div>
</body></html>"""

ARTICLE_HTML = """<html><head><script>var tracking = 1;</script></head>
<body><nav>Home | About | Login</nav>
<p>Nagpur had an estimated population of about 2.9 million people.</p>
<footer>Copyright junk</footer></body></html>"""


def _serve(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


class _WebHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/html/":
            q = urllib.parse.parse_qs(parsed.query).get("q", [""])[0]
            if "broken" in q:
                self.send_response(500)
                self.end_headers()
                return
            body = SEARCH_HTML.format(
                u1=urllib.parse.quote(base + "/article", safe=""),
                u2=urllib.parse.quote(base + "/article2", safe=""),
            )
        elif parsed.path.startswith("/article"):
            body = ARTICLE_HTML
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class FakeWeb:
    def __init__(self):
        self.server = _serve(_WebHandler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class _LLMHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(body)
        reply = self.server.policy(body["messages"])
        data = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": reply}}]
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def scripted_policy(messages, web_base):
    """Behaves like a small model that follows the agent's prompts correctly."""
    prompt = messages[-1]["content"]
    if "Break the user's task" in prompt:
        return json.dumps({"steps": [
            "search for the population of Nagpur",
            "use python to compute 10 percent of that population",
        ]})
    if "web search query" in prompt:
        return json.dumps({"query": "Nagpur help"})
    if prompt.startswith("Task:") and "final answer" in prompt:
        return "Nagpur has about 2.9 million people, so 10 percent is about 290,000."
    if "Current step:" in prompt:
        step = prompt.split("Current step:")[1].split("\n")[0]
        last = prompt.split("Notes from the previous action:")[1].strip()
        if "search" in step and last == "none":
            return json.dumps({"tool": "web_search", "args": {"query": "Nagpur population"}})
        if "search" in step and "article" in last:
            url = last.split('"url": "')[1].split('"')[0]
            return json.dumps({"tool": "fetch_page", "args": {"url": url}})
        if "search" in step and "2.9 million" in last:
            return json.dumps({"tool": "finish", "args": {"answer": "population is 2.9 million"}})
        if "python" in step and last == "none":
            return json.dumps({"tool": "run_python", "args": {"code": "print(2900000 * 0.1)"}})
        if "python" in step:
            return json.dumps({"tool": "finish", "args": {"answer": "290000.0"}})
    return "I am not sure."


class FakeLLM:
    def __init__(self, policy):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _LLMHandler)
        self.server.calls = []
        self.server.policy = policy
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    @property
    def calls(self):
        return self.server.calls

    def close(self):
        self.server.shutdown()
