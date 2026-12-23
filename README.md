# Anvil

## What it is

A small planning agent with no stored knowledge. It:
1. Splits a big task into small steps (the "brain").
2. Searches the web and reads pages for facts.
3. Runs Python to test code.
4. Searches for help when a step gets stuck.

Zero third-party dependencies (standard library only).

## Run it

1. Install a local model server, e.g. [Ollama](https://ollama.com), and pull a small model:
   `ollama pull qwen2.5:3b`
2. From the repo root:
   `python3 -m anvil "write a python function that checks if a number is prime, and test it"`

Options: `--model`, `--url`, `--max-steps`.

## Test (no model or internet needed)

`python3 -m unittest discover -s tests -v`
