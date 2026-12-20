"""Model memory estimator for low-bit weights and attention KV caches.

This estimates storage; it does not quantize a checkpoint or write GGUF. Use
llama.cpp/Ollama for production conversion and validate measured peak memory.
"""

from __future__ import annotations

import argparse

from .config import get_config, preset_names

GIB = 1024**3


def estimate_memory(
    parameter_count: int,
    *,
    weight_bits: float = 4.7,
    context_tokens: int = 8_192,
    num_layers: int = 32,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    kv_bytes_per_value: float = 2.0,
    runtime_reserve_gib: float = 0.8,
) -> dict[str, float]:
    """Estimate weights, KV cache, a runtime reserve and total in GiB.

    ``weight_bits`` is effective bits including quantization metadata. The KV
    estimate assumes a standard dense GQA decoder and is not exact for hybrid
    recurrent/attention architectures.
    """
    if parameter_count <= 0 or context_tokens <= 0:
        raise ValueError("parameter_count and context_tokens must be positive")
    if weight_bits <= 0 or num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("weight and architecture dimensions must be positive")
    if kv_bytes_per_value <= 0 or runtime_reserve_gib < 0:
        raise ValueError("KV precision must be positive and runtime reserve non-negative")
    weights = parameter_count * weight_bits / 8 / GIB
    kv = (
        context_tokens
        * num_layers
        * 2  # key and value
        * num_kv_heads
        * head_dim
        * kv_bytes_per_value
        / GIB
    )
    total = weights + kv + runtime_reserve_gib
    return {"weights_gib": weights, "kv_cache_gib": kv, "runtime_reserve_gib": runtime_reserve_gib, "total_gib": total}


def format_gib(value: float) -> str:
    return f"{value:.2f} GiB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=preset_names(), default="anvil-4b")
    parser.add_argument("--context", type=int, default=8_192, help="active context length")
    parser.add_argument("--bits", type=float, default=4.7, help="effective quantized bits/weight")
    parser.add_argument("--budget-gib", type=float, default=8.0)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8, 16, 32), default=16)
    args = parser.parse_args()
    config = get_config(args.model)
    result = estimate_memory(
        config.parameter_count(),
        weight_bits=args.bits,
        context_tokens=args.context,
        num_layers=config.num_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        kv_bytes_per_value=args.kv_bits / 8,
    )
    print(f"{args.model}: approximately {config.parameter_count():,} parameters")
    print(f"  quantized weights: {format_gib(result['weights_gib'])} at {args.bits:g} effective bits/weight")
    print(f"  KV cache:          {format_gib(result['kv_cache_gib'])} at {args.context:,} tokens / {args.kv_bits}-bit")
    print(f"  runtime reserve:   {format_gib(result['runtime_reserve_gib'])} (estimate; runtime-dependent)")
    print(f"  total estimate:    {format_gib(result['total_gib'])} / {args.budget_gib:.2f} GiB")
    if result["total_gib"] > args.budget_gib:
        print("  RESULT: over budget; reduce context, use fewer KV bits, or choose a smaller model.")
    else:
        print("  RESULT: estimate is under budget; verify peak memory on the actual runtime and device.")
    print("  Note: architecture/runtime overhead varies; this is not a fit guarantee.")


if __name__ == "__main__":
    main()
