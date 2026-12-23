"""Tools the brain can use. Knowledge comes from the web, not from local storage."""
import html
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from html.parser import HTMLParser

UA = "Mozilla/5.0 (compatible; AnvilAgent/0.1)"
MAX_CHARS = 4000
SEARCH_URL = os.environ.get("ANVIL_SEARCH_URL", "https://html.duckduckgo.com/html/")


def _get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def web_search(query, max_results=5):
    """Search DuckDuckGo's HTML endpoint. Returns a list of {title, url, snippet}."""
    url = SEARCH_URL + "?" + urllib.parse.urlencode({"q": query})
    page = _get(url)
    results = []
    for m in re.finditer(
        r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
        r'class="result__snippet"[^>]*>(.*?)</a>',
        page,
        re.S,
    ):
        link, title, snippet = m.groups()
        link = html.unescape(link)
        # DuckDuckGo wraps links as //duckduckgo.com/l/?uddg=<real url>
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(link).query)
        if "uddg" in qs:
            link = qs["uddg"][0]
        results.append({
            "title": _strip_tags(title),
            "url": link,
            "snippet": _strip_tags(snippet),
        })
        if len(results) >= max_results:
            break
    return results


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def fetch_page(url, max_chars=MAX_CHARS):
    """Download a page and return its readable text, truncated."""
    parser = _TextExtractor()
    parser.feed(_get(url))
    text = re.sub(r"\s+", " ", " ".join(parser.parts))
    return text[:max_chars]


def run_python(code, timeout=10):
    """Run a Python snippet in a separate process with a time limit."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, path],
                cwd=d,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = (proc.stdout + proc.stderr)[-MAX_CHARS:]
            return f"exit={proc.returncode}\n{out}"
        except subprocess.TimeoutExpired:
            return f"error: timed out after {timeout}s"


def _strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


TOOLS = {
    "web_search": lambda args: web_search(args["query"]),
    "fetch_page": lambda args: fetch_page(args["url"]),
    "run_python": lambda args: run_python(args["code"]),
}

TOOL_HELP = """\
- web_search: {"query": "..."}  -> list of results (title, url, snippet)
- fetch_page: {"url": "https://..."} -> readable text of a page
- run_python: {"code": "..."} -> output of running the Python code
- finish: {"answer": "..."} -> you are done; give the final result
"""
