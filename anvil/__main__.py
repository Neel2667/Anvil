import argparse
import urllib.error

from .agent import Agent
from .llm import Brain


def main():
    p = argparse.ArgumentParser(prog="anvil", description="Small AI agent: plans, searches the web, runs code.")
    p.add_argument("task", help="the task to solve")
    p.add_argument("--model", default="qwen2.5:3b", help="model name on your local server")
    p.add_argument("--url", default="http://localhost:11434/v1", help="OpenAI-compatible base URL")
    p.add_argument("--max-steps", type=int, default=8)
    args = p.parse_args()

    agent = Agent(Brain(args.url, args.model), max_steps=args.max_steps)
    try:
        print(agent.run(args.task))
    except urllib.error.URLError as e:
        raise SystemExit(
            f"Could not reach the model server at {args.url} ({e.reason}).\n"
            "Start it first, e.g. `ollama serve`, and check --url and --model."
        )


if __name__ == "__main__":
    main()
