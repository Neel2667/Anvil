"""Black-box distillation data generation and response-only QLoRA/SFT.

Distillation requires teacher-generated examples (or a strong open teacher).
This module can generate examples from any authorized OpenAI-compatible API,
then fine-tune a smaller Hugging Face causal LM using LoRA/QLoRA. It does not
perform white-box logits/KL distillation and does not call any teacher by
itself unless the explicit ``generate`` command is used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def _read_prompts(path: str | Path) -> list[str]:
    prompts: list[str] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if isinstance(record, str):
                prompt = record
            elif isinstance(record, dict):
                prompt = record.get("prompt")
            else:
                prompt = None
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{path}:{line_no}: expected a JSON string or object with string 'prompt'")
            prompts.append(prompt)
    return prompts


def generate_examples(
    prompts_path: str | Path,
    output_path: str | Path,
    *,
    teacher_url: str,
    teacher_model: str,
    api_key: str | None = None,
    max_tokens: int = 1_024,
    temperature: float = 0.2,
) -> int:
    parsed = urlparse(teacher_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("teacher URL must be an http(s) OpenAI-compatible base URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("do not put credentials or query parameters in the teacher URL")
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    prompts = _read_prompts(prompts_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    endpoint = teacher_url.rstrip("/") + "/v1/chat/completions"
    count = 0
    with destination.open("w", encoding="utf-8") as output:
        for index, prompt in enumerate(prompts, start=1):
            body = json.dumps(
                {
                    "model": teacher_model,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Answer the task accurately. Give a concise solution and a brief justification; "
                                "do not reveal hidden chain-of-thought.\n\nTask:\n" + prompt
                            ),
                        }
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False,
                }
            ).encode("utf-8")
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            request = Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urlopen(request, timeout=300) as response:
                    result = json.loads(response.read().decode("utf-8"))
                answer = result["choices"][0]["message"]["content"]
            except HTTPError as exc:
                detail = exc.read(2_000).decode("utf-8", errors="replace")
                raise RuntimeError(f"teacher endpoint returned HTTP {exc.code}: {detail}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                raise RuntimeError(f"teacher request {index} failed: {exc}") from exc
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"teacher response {index} was not a chat-completions response") from exc
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError(f"teacher response {index} was empty")
            output.write(json.dumps({"prompt": prompt, "response": answer}, ensure_ascii=False) + "\n")
            output.flush()
            count += 1
            print(f"generated {index}/{len(prompts)}", file=sys.stderr, flush=True)
    return count


def _format_example(tokenizer, record: dict[str, object], max_length: int) -> tuple[list[int], int] | None:
    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        normalized = []
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
                raise ValueError("messages must contain role/content strings")
            normalized.append({"role": message["role"], "content": message["content"]})
        if normalized[-1]["role"] != "assistant":
            raise ValueError("messages-form examples must end with an assistant response")
        prefix_messages = normalized[:-1]
        if getattr(tokenizer, "chat_template", None):
            prefix = tokenizer.apply_chat_template(
                prefix_messages, tokenize=True, add_generation_prompt=True
            )
            full = tokenizer.apply_chat_template(normalized, tokenize=True, add_generation_prompt=False)
            prefix_ids = list(prefix)
            input_ids = list(full)
        else:
            prompt_text = "\n".join(f"{item['role'].title()}: {item['content']}" for item in prefix_messages)
            answer_text = normalized[-1]["content"]
            prefix_ids = tokenizer(prompt_text + "\nAssistant:", add_special_tokens=True)["input_ids"]
            input_ids = tokenizer(prompt_text + "\nAssistant: " + answer_text, add_special_tokens=True)["input_ids"]
    else:
        prompt = record.get("prompt")
        response = record.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise ValueError("each example needs string 'prompt' and 'response', or a 'messages' array")
        if getattr(tokenizer, "chat_template", None):
            prompt_messages = [{"role": "user", "content": prompt}]
            full_messages = prompt_messages + [{"role": "assistant", "content": response}]
            prefix_ids = tokenizer.apply_chat_template(
                prompt_messages, tokenize=True, add_generation_prompt=True
            )
            input_ids = tokenizer.apply_chat_template(
                full_messages, tokenize=True, add_generation_prompt=False
            )
            prefix_ids = list(prefix_ids)
            input_ids = list(input_ids)
        else:
            prefix_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
            input_ids = tokenizer(prompt + response, add_special_tokens=True)["input_ids"]

    prefix_length = 0
    for left, right in zip(prefix_ids, input_ids):
        if left != right:
            break
        prefix_length += 1
    if not prefix_length and prefix_ids:
        raise ValueError("could not align prompt tokens with full sample; check the tokenizer chat template")
    input_ids = input_ids[:max_length]
    prefix_length = min(prefix_length, len(input_ids))
    if len(input_ids) < 2 or prefix_length >= len(input_ids):
        return None
    return input_ids, prefix_length


class _SFTDataset:
    def __init__(self, rows: list[dict[str, object]], tokenizer, max_length: int) -> None:
        self.examples = []
        for row_number, row in enumerate(rows, start=1):
            example = _format_example(tokenizer, row, max_length)
            if example is not None:
                self.examples.append(example)
            if row_number % 5_000 == 0:
                print(f"tokenized {row_number}/{len(rows)} examples", file=sys.stderr)
        if not self.examples:
            raise ValueError("no trainable examples: check that responses are present and fit max-length")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        input_ids, prefix_length = self.examples[index]
        labels = list(input_ids)
        labels[:prefix_length] = [-100] * prefix_length
        return {"input_ids": input_ids, "labels": labels}


def _load_training_rows(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError("training data has no records")
    return rows


def train_qlora(args: argparse.Namespace) -> None:
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:  # pragma: no cover - optional heavyweight dependencies
        raise RuntimeError("QLoRA requires the optional stack; install with `pip install -e '.[qlora]'`") from exc

    rows = _load_training_rows(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer needs an EOS or padding token")
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = _SFTDataset(rows, tokenizer, args.max_length)

    model_kwargs: dict[str, object] = {"trust_remote_code": False}
    if args.load_in_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("4-bit QLoRA via bitsandbytes requires a supported CUDA GPU")
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    target_modules = [value.strip() for value in args.target_modules.split(",") if value.strip()]
    if not target_modules:
        raise ValueError("--target-modules cannot be empty")
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    use_cuda = torch.cuda.is_available()
    bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        bf16=bf16,
        fp16=bool(use_cuda and not bf16),
        optim="paged_adamw_8bit" if args.load_in_4bit else "adamw_torch",
        max_grad_norm=1.0,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=_make_collator(tokenizer.pad_token_id, torch),
    )
    trainer.train()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"saved adapter/checkpoint to {args.output_dir}")
    print("This is response-only black-box SFT, not teacher-logit/KL distillation.")


def merge_adapter(args: argparse.Namespace) -> None:
    """Merge a trained PEFT adapter into the same base checkpoint."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional heavyweight dependencies
        raise RuntimeError("merging requires PyTorch, Transformers and PEFT; install with `pip install -e '.[qlora]'`") from exc

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    wrapped = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    merged = wrapped.merge_and_unload(safe_merge=True)
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(destination, safe_serialization=True, max_shard_size="2GB")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    tokenizer.save_pretrained(destination)
    print(f"merged adapter into {destination}; use llama.cpp/Ollama tooling to convert/quantize for local inference")
    print("Make sure the base checkpoint/revision is identical to the one used to train the adapter.")


def _make_collator(pad_token_id: int, torch):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, object]:
        max_length = max(len(row["input_ids"]) for row in batch)
        ids = torch.full((len(batch), max_length), pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), max_length), -100, dtype=torch.long)
        attention = torch.zeros((len(batch), max_length), dtype=torch.long)
        for index, row in enumerate(batch):
            length = len(row["input_ids"])
            ids[index, :length] = torch.tensor(row["input_ids"], dtype=torch.long)
            labels[index, :length] = torch.tensor(row["labels"], dtype=torch.long)
            attention[index, :length] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attention}

    return collate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="ask an authorized teacher for response examples")
    generate.add_argument("--prompts", required=True, help="JSONL string or {\"prompt\": ...} rows")
    generate.add_argument("--output", required=True, help="destination JSONL for prompt/response pairs")
    generate.add_argument("--teacher-url", required=True, help="OpenAI-compatible base URL (no credentials in URL)")
    generate.add_argument("--teacher-model", required=True)
    generate.add_argument("--api-key-env", default="ANVIL_TEACHER_API_KEY")
    generate.add_argument("--max-tokens", type=int, default=1_024)
    generate.add_argument("--temperature", type=float, default=0.2)

    train_parser = subparsers.add_parser("train", help="train a QLoRA/LoRA adapter from teacher response pairs")
    train_parser.add_argument("--base-model", required=True, help="local path or Hugging Face model id")
    train_parser.add_argument("--data", required=True, help="JSONL prompt/response rows or messages arrays")
    train_parser.add_argument("--output-dir", default="runs/anvil-distilled")
    train_parser.add_argument("--load-in-4bit", action="store_true", help="use bitsandbytes NF4 QLoRA on CUDA")
    train_parser.add_argument("--max-length", type=int, default=1_024)
    train_parser.add_argument("--epochs", type=float, default=1.0)
    train_parser.add_argument("--gradient-accumulation", type=int, default=8)
    train_parser.add_argument("--learning-rate", type=float, default=2e-4)
    train_parser.add_argument("--rank", type=int, default=16)
    train_parser.add_argument("--alpha", type=int, default=16)
    train_parser.add_argument("--dropout", type=float, default=0.0)
    train_parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="comma-separated PEFT target module names",
    )
    train_parser.add_argument("--logging-steps", type=int, default=10)

    merge_parser = subparsers.add_parser("merge", help="merge a saved LoRA adapter into its original base checkpoint")
    merge_parser.add_argument("--base-model", required=True)
    merge_parser.add_argument("--adapter", required=True, help="directory containing the saved PEFT adapter")
    merge_parser.add_argument("--output-dir", required=True, help="destination for merged safetensors checkpoint")
    merge_parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")

    args = parser.parse_args()
    try:
        if args.command == "generate":
            api_key = os.environ.get(args.api_key_env)
            count = generate_examples(
                args.prompts,
                args.output,
                teacher_url=args.teacher_url,
                teacher_model=args.teacher_model,
                api_key=api_key,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            print(f"wrote {count} teacher examples to {args.output}")
            print("Only send prompts to a teacher you are authorized to use; avoid confidential data unless approved.")
        elif args.command == "train":
            if args.max_length < 2 or args.epochs <= 0 or args.gradient_accumulation < 1:
                raise ValueError("max-length >= 2, epochs > 0, and gradient accumulation >= 1 are required")
            train_qlora(args)
        else:
            merge_adapter(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
