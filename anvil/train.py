"""Train a small Anvil reference Transformer from scratch on local text.

This is an educational smoke-test trainer for the ``tiny`` and ``debug``
shapes. It is not a 4B pretraining recipe. Scaling a 4B model requires a large
training cluster; for an 8 GB target, use QLoRA/distillation instead.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict
from pathlib import Path

from .config import get_config
from .tokenizer import BPETokenizer


def train(args: argparse.Namespace) -> Path:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError("scratch training requires PyTorch; run `pip install -e '.[train]'`") from exc

    from .model import AnvilLM

    if args.steps < 1 or args.batch_size < 1 or args.sequence_length < 2:
        raise ValueError("steps/batch-size must be positive and sequence-length at least 2")
    config = get_config(args.config, max_seq_len=args.sequence_length)
    if config.parameter_count() > 100_000_000:
        raise ValueError("scratch trainer is limited to <=100M parameters; use QLoRA for a pretrained base")
    text_path = Path(args.data)
    text = text_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("training text is empty")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else output / "tokenizer.json"
    if tokenizer_path.exists():
        tokenizer = BPETokenizer.load(tokenizer_path)
    else:
        tokenizer = BPETokenizer.train(text, vocab_size=config.vocab_size)
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(tokenizer_path)
    if tokenizer.vocab_size > config.vocab_size:
        raise ValueError(
            f"tokenizer has {tokenizer.vocab_size} ids, but {args.config} only has {config.vocab_size}; "
            "retrain tokenizer or use a matching config"
        )
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    sequence_length = min(args.sequence_length, config.max_seq_len)
    if tokens.numel() <= sequence_length:
        raise ValueError(f"need more than {sequence_length} tokens; got {tokens.numel()}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = AnvilLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)
    print(
        f"training {args.config} ({model.count_parameters():,} parameters) on {device}; "
        f"{tokens.numel():,} byte-BPE tokens, context={sequence_length}",
        flush=True,
    )
    if args.config == "debug":
        print("note: this toy scratch run is for learning/testing, not competitive pretraining", flush=True)

    rng = random.Random(args.seed)
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for _ in range(args.grad_accumulation):
            starts = [rng.randrange(0, tokens.numel() - sequence_length) for _ in range(args.batch_size)]
            batch = torch.stack([tokens[start : start + sequence_length] for start in starts]).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported()),
            ):
                result = model(batch, labels=batch)
                loss = result["loss"] / args.grad_accumulation
            loss.backward()
            running_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"step {step:>5}/{args.steps} | loss {running_loss:.4f} nats", flush=True)
        if args.save_every > 0 and step % args.save_every == 0:
            checkpoint = output / f"step-{step}.pt"
            torch.save(
                {"model": model.state_dict(), "config": asdict(config), "step": step},
                checkpoint,
            )
            print(f"saved {checkpoint}", flush=True)

    final_path = output / "final.pt"
    torch.save({"model": model.state_dict(), "config": asdict(config), "step": args.steps}, final_path)
    tokenizer.save(tokenizer_path)
    print(f"saved final checkpoint to {final_path}")
    print("Load only checkpoints you created or otherwise trust; PyTorch .pt files use pickle internally.")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="small UTF-8 text file for the educational scratch run")
    parser.add_argument("--config", choices=("tiny", "debug"), default="tiny")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--output-dir", default="runs/anvil-scratch")
    parser.add_argument("--tokenizer", help="reuse a tokenizer JSON; defaults to OUTPUT_DIR/tokenizer.json")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or another torch device string")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.grad_accumulation < 1 or args.log_every < 1:
        parser.error("--grad-accumulation and --log-every must be positive")
    try:
        train(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
