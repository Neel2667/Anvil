"""Generate text from an Anvil scratch-training checkpoint.

This loads only the tiny/debug reference checkpoints produced by ``anvil.train``
and does not load external model weights or remote code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import ModelConfig
from .tokenizer import BPETokenizer


def generate(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    prompt: str,
    *,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 40,
    device_name: str = "auto",
) -> str:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional install
        raise RuntimeError("generation requires PyTorch; install with `pip install -e '.[train]'`") from exc
    from .model import AnvilLM

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("checkpoint is missing its model config")
    config = ModelConfig(**checkpoint["config"])
    tokenizer = BPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size > config.vocab_size:
        raise ValueError("tokenizer vocabulary is larger than the checkpoint's model vocabulary")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
    model = AnvilLM(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("prompt must not be empty")
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k or None,
    )[0]
    return tokenizer.decode(output_ids.tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="trusted tiny/debug .pt checkpoint from anvil.train")
    parser.add_argument("--tokenizer", help="tokenizer JSON (defaults to CHECKPOINT sibling tokenizer.json)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8, help="use 0 for greedy decoding")
    parser.add_argument("--top-k", type=int, default=40, help="set 0 to disable top-k")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.top_k < 0:
        parser.error("--max-new-tokens must be positive and --top-k non-negative")
    checkpoint = Path(args.checkpoint)
    tokenizer = Path(args.tokenizer) if args.tokenizer else checkpoint.parent / "tokenizer.json"
    try:
        print(
            generate(
                checkpoint,
                tokenizer,
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                device_name=args.device,
            )
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
