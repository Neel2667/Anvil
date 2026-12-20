"""Train a tiny character-level bigram model with NumPy only.

This is a CPU smoke test and a teaching aid, not an LLM or Transformer. It
learns next-character transitions from a tiny built-in corpus in seconds.
"""

from __future__ import annotations

import argparse
import math

import numpy as np


CORPUS = """Anvil builds small language models.\n
A useful model learns patterns from data and predicts what comes next.\n
Train carefully. Test honestly. Keep the context and memory budget in mind.\n
Anvil learns one character at a time, then samples a short continuation.\n"""


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def train_demo(steps: int = 200, learning_rate: float = 0.8, seed: int = 7) -> tuple[float, str]:
    if steps < 1:
        raise ValueError("steps must be positive")
    chars = sorted(set(CORPUS))
    char_to_id = {char: index for index, char in enumerate(chars)}
    encoded = np.asarray([char_to_id[char] for char in CORPUS], dtype=np.int64)
    x_ids, y_ids = encoded[:-1], encoded[1:]
    vocab_size = len(chars)
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.01, size=(vocab_size, vocab_size))
    bias = np.zeros(vocab_size)
    final_loss = math.inf

    for step in range(steps):
        logits = weights[x_ids] + bias
        probabilities = _softmax(logits)
        final_loss = float(-np.log(probabilities[np.arange(len(y_ids)), y_ids] + 1e-12).mean())
        grad = probabilities
        grad[np.arange(len(y_ids)), y_ids] -= 1.0
        grad /= len(y_ids)
        grad_weights = np.zeros_like(weights)
        np.add.at(grad_weights, x_ids, grad)
        grad_bias = grad.sum(axis=0)
        # A mild decay makes the demo stable at its deliberately large learning rate.
        rate = learning_rate / math.sqrt(1 + step / 50)
        weights -= rate * grad_weights
        bias -= rate * grad_bias

    start_id = char_to_id.get("A", 0)
    generated = [start_id]
    for _ in range(180):
        probs = _softmax((weights[generated[-1]] + bias)[None, :])[0]
        generated.append(int(rng.choice(vocab_size, p=probs)))
    result = "".join(chars[index] for index in generated)
    return final_loss, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.8)
    args = parser.parse_args()
    loss, sample = train_demo(args.steps, args.learning_rate)
    print(f"trained a {len(set(CORPUS))}-character bigram language model for {args.steps} steps")
    print(f"final next-character loss: {loss:.4f} nats")
    print("sample:")
    print(sample)


if __name__ == "__main__":
    main()
