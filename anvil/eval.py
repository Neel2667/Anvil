"""A small local evaluation runner for prompt/expected-answer JSONL cases.

This is not an implementation of MMLU, GPQA, SWE-bench, or any leaderboard.
Use licensed benchmark harnesses and their official scoring rules for those.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class EvalCase:
    prompt: str | None
    messages: list[dict[str, str]] | None
    expected: str
    expected_contains: bool = False


def load_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict) or not isinstance(item.get("expected"), str):
                raise ValueError(f"{path}:{line_number}: each case needs string 'expected'")
            prompt = item.get("prompt")
            messages = item.get("messages")
            if not isinstance(prompt, str) and not isinstance(messages, list):
                raise ValueError(f"{path}:{line_number}: provide 'prompt' or 'messages'")
            if messages is not None and not all(
                isinstance(message, dict)
                and isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str)
                for message in messages
            ):
                raise ValueError(f"{path}:{line_number}: messages must have string role/content fields")
            cases.append(EvalCase(prompt, messages, item["expected"], bool(item.get("expected_contains", False))))
    return cases


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    # Keep decimal points and signed numbers, but ignore surrounding prose punctuation.
    tokens = re.findall(r"[-+]?\d+(?:\.\d+)?%?|[^\W\d_]+(?:['’][^\W\d_]+)*", text, flags=re.UNICODE)
    return " ".join(tokens)


def is_correct(prediction: str, case: EvalCase) -> bool:
    expected = normalize(case.expected)
    actual = normalize(prediction)
    if not expected:
        return False
    if not case.expected_contains:
        return actual == expected
    # Token-boundary match prevents (for example) expected "42" matching "142".
    return f" {expected} " in f" {actual} "


def query_chat(base_url: str, model: str, messages: list[dict[str, str]], timeout: float = 300.0) -> str:
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps({"model": model, "messages": messages, "temperature": 0}).encode("utf-8")
    request = Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read(2_000).decode("utf-8", errors="replace")
        raise RuntimeError(f"chat endpoint returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"could not reach {endpoint}: {exc}") from exc
    try:
        return result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("endpoint response did not contain choices[0].message.content") from exc


def evaluate(
    cases: list[EvalCase],
    *,
    base_url: str,
    model: str,
) -> tuple[int, list[tuple[EvalCase, str, bool]]]:
    results: list[tuple[EvalCase, str, bool]] = []
    correct = 0
    for index, case in enumerate(cases, start=1):
        messages = case.messages or [{"role": "user", "content": case.prompt or ""}]
        prediction = query_chat(base_url, model, messages)
        passed = is_correct(prediction, case)
        correct += int(passed)
        results.append((case, prediction, passed))
        print(f"[{index}/{len(cases)}] {'PASS' if passed else 'FAIL'}: {prediction[:160]!r}")
    return correct, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="JSONL rows with prompt/expected or messages/expected")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True, help="model name understood by the backend")
    args = parser.parse_args()
    try:
        cases = load_cases(args.dataset)
        if not cases:
            parser.error("dataset contains no evaluation cases")
        correct, _ = evaluate(cases, base_url=args.base_url, model=args.model)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"\nExact/contains accuracy: {correct}/{len(cases)} = {correct / len(cases):.1%}")
    print("This is a local smoke-test score, not a standardized benchmark result.")


if __name__ == "__main__":
    main()
