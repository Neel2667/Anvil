# Anvil — Small Models, Serious Evaluation

**Goal:** build a language-model system that can run within an 8 GB memory budget and compete with frontier systems on clearly chosen tasks—not pretend a laptop-trained checkpoint is a drop-in replacement for Claude Mythos across every capability.

We keep the ambition and the evidence separate. Anvil is currently a **research/training scaffold**, not a released or pretrained Anvil checkpoint. The useful path is to start from a well-licensed open model, distill strong task examples into it, quantize it, add retrieval/tools, and measure the result on held-out tasks.

## What the research says

- Anthropic describes Mythos as a frontier capability class and limits access to vetted programs. Its published Mythos Preview security work reports advanced vulnerability-finding and exploitation performance. That is a much higher bar than small-model inference alone.
- Distillation can make small models unusually capable on a **specific** skill. DeepSeek's own R1 report lists its 7B distilled model at 55.5% pass@1 on AIME 2024 and 92.8% on MATH-500. Those are strong math results—not evidence of general Mythos parity.
- Eight gigabytes is a **deployment** constraint, not enough information by itself to define the model: CPU-only 8 GB system RAM is tighter than an 8 GB GPU, and weights are only part of memory. KV cache grows with context; the OS, runtime, and activations need room too.
- The practical route is **open base → high-quality teacher examples → response-only LoRA/QLoRA → quantized inference → RAG/tools → honest evaluation**. It does not require inventing a frontier model architecture from random weights on one laptop.

The detailed evidence and limits are in [`RESEARCH.md`](RESEARCH.md).

## What is implemented

| File | Status / purpose |
|---|---|
| `anvil/model.py` | Readable PyTorch decoder reference: RMSNorm, RoPE, grouped-query attention, SwiGLU. Small experiments only; no fused kernels or KV-cache serving. |
| `anvil/config.py` | `tiny`/`debug` shapes for experiments plus hypothetical 4B/9B shape estimates. The 4B/9B shapes are **not trained checkpoints**. |
| `anvil/tiny.py` | NumPy-only, character-level **bigram** demo that learns next-character transitions. It is not a Transformer or competitive language model. |
| `anvil/tokenizer.py` | Educational byte-level BPE trainer/encoder for small corpora. Use the pretrained base model's tokenizer for real fine-tuning. |
| `anvil/train.py` | Tiny/debug scratch-training loop. Explicitly capped below 100M parameters; not a 4B pretraining script. |
| `anvil/generate.py` | Generate from a trusted tiny/debug checkpoint produced by `anvil.train`. |
| `anvil/distill.py` | Generate examples via an explicitly configured OpenAI-compatible teacher endpoint, run response-only LoRA/QLoRA SFT, and merge an adapter back into its base. This is black-box SFT, **not** teacher-logit/KL distillation. |
| `anvil/quantize.py` | Transparent weight/KV memory estimator. It does not quantize or export GGUF. |
| `anvil/rag.py` | Dependency-free TF-IDF retrieval baseline and text chunking. |
| `anvil/agent.py` | Bounded tool loop plus AST-validated arithmetic and optional local-document search. No shell execution. |
| `anvil/client.py` | Small OpenAI-compatible client for a local runtime/bridge; can be passed directly to the agent loop. |
| `anvil/serve.py` | Small OpenAI-compatible bridge to a local Ollama-compatible runtime. It does not load model weights. Streaming is not supported. |
| `anvil/eval.py` | Local prompt/answer smoke-test runner. Not a MMLU, GPQA, SWE-bench, or leaderboard implementation. |

## Quickstart

Python 3.10+ and NumPy are enough for the small demos:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .

python -m anvil.tiny --steps 200
python -m anvil.quantize --model anvil-4b --context 4096
python -m unittest discover -s tests -v
```

The estimator uses the **generic dense GQA shape implemented here**, assumes 4.7 effective bits per quantized weight, and shows its KV/runtime assumptions. It is a planning aid—not a fit guarantee, measured peak, or a GGUF converter. At 8 GB *total system RAM*, leave room for the OS; an 8 GB VRAM card has a separate host-RAM budget.

### Run a pretrained model locally

For an actual chat model, install a local runtime such as Ollama, download an open model whose licence and hardware requirements you have checked, and run it there. Anvil does not download weights automatically. Example (check the current tag and model card first):

```bash
ollama run qwen2.5:1.5b
```

To expose the local Ollama-compatible API through Anvil's bridge (in a second terminal):

```bash
python -m anvil.serve --host 0.0.0.0 --port 8080 --upstream http://127.0.0.1:11434
```

Then send a non-streaming chat request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5:1.5b","messages":[{"role":"user","content":"Explain attention in one paragraph."}],"stream":false}'
```

You can connect the same endpoint to Anvil's bounded local-document search + calculator loop:

```python
from anvil.agent import DEFAULT_TOOLS, make_search_tool, run_agent
from anvil.client import OpenAICompatibleClient
from anvil.rag import TFIDFIndex, add_directory

index = TFIDFIndex()
add_directory(index, "./my-docs")
tools = dict(DEFAULT_TOOLS)
tools["search"] = make_search_tool(index)
client = OpenAICompatibleClient("http://127.0.0.1:8080", "qwen2.5:1.5b")
answer = run_agent("What do our docs say about the release process?", client.complete, tools)
print(answer)
```

### Distill and fine-tune (GPU path)

The provided sample prompts are examples, not a meaningful training set. First generate a sizable, diverse set of teacher answers with an endpoint you are authorized to use. The URL is a **base URL**; any key is read from an environment variable and never placed in the URL or source code:

```bash
python -m pip install -e '.[qlora]'
export ANVIL_TEACHER_API_KEY='your-key-from-your-provider'  # optional for local endpoints
python -m anvil.distill generate \
  --prompts examples/prompts.jsonl \
  --output /tmp/anvil-teacher-pairs.jsonl \
  --teacher-url https://your-authorized-endpoint \
  --teacher-model your-teacher-model
```

Only send data to a teacher service if you are authorized to do so; do not send confidential/private data without approval. Next, adapt a compatible 1–3B open base model using QLoRA on a supported CUDA GPU. Start with short context and a small pilot; 8 GB GPU fine-tuning can still OOM, and compatibility depends on the base architecture and installed libraries:

```bash
python -m anvil.distill train \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --data /tmp/anvil-teacher-pairs.jsonl \
  --load-in-4bit --max-length 512 \
  --output-dir runs/anvil-adapter
```

The output is an adapter/checkpoint, not a standalone merged model. Check the base model's license, tokenizer/chat template, module names, and current Transformers support before training. This code trains only on the assistant response tokens and does not implement white-box teacher-logit matching or GRPO. If you want a merged Hugging Face checkpoint, use the exact same base model/revision and a machine with enough memory and disk (merging may exceed the 8 GB target):

```bash
python -m anvil.distill merge \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter runs/anvil-adapter \
  --output-dir runs/anvil-merged
```

Then use a compatible `llama.cpp` conversion/quantization workflow to create GGUF Q4_K_M. Anvil's `quantize.py` only estimates memory; it does not export weights.

### Run the QLoRA job on GitHub Actions

Yes—GitHub Actions can run this training job **if the repository can use a GPU runner**. Standard runners have no NVIDIA GPU. GitHub-hosted GPU larger runners require an organization on GitHub Team or Enterprise Cloud; GitHub's documented Linux GPU size is a Tesla T4 with 16 GB VRAM and 28 GB host RAM. GPU runner usage is billed; check the current billing page before enabling it (the current listed Linux GPU rate is $0.052/minute, about $3.12/hour) ([runner specs](https://docs.github.com/en/actions/reference/runners/larger-runners), [pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing)).

1. Create/enable a Linux GPU larger runner for this repository. Alternatively, use an authorized self-hosted GPU runner. The default standard runner will fail the GPU preflight before installing the training stack.
2. In **Settings → Secrets and variables → Actions → Variables**, set `ANVIL_GPU_RUNNER_LABELS` to a JSON array containing the runner label, for example `["anvil-gpu-t4"]` (use the exact label shown by GitHub; for a self-hosted runner, use all required labels such as `["self-hosted", "linux", "x64", "gpu"]`).
3. Add a reviewed JSONL training file to the repo, then open **Actions → Train Anvil adapter (manual) → Run workflow**. Provide the relative file path. The example file has only five rows and is deliberately just a smoke test; the workflow warns when fewer than 100 examples are supplied.
4. On success, download the `anvil-lora-adapter-*` artifact from the workflow run. It contains a LoRA adapter, **not** a standalone model, and expires after seven days. Keep the matching base model and run manifest.

The workflow is manual-only, QLoRA-fine-tunes the 1.5B starter for one epoch, checks that CUDA is usable, and never uploads weights back into Git. **Do not commit private documents, user data, secrets, or teacher outputs to a public repository.** For private datasets, keep them in approved private storage and add an authenticated download step instead of committing them. This is a fine-tuning run on a hosted GPU, not training a foundation model from scratch.

### Build the tiny reference model from scratch

This is for understanding and tests, not competitive quality. Keep the text file small:

```bash
python -m anvil.train --data path/to/small-corpus.txt --config tiny --steps 300
python -m anvil.generate \
  --checkpoint runs/anvil-scratch/final.pt \
  --prompt "Anvil learns"
```

The implementation deliberately rejects full 4B/9B scratch training. A 4B model from random initialization needs enormous compute/data and optimizer memory; the practical 8 GB path is fine-tuning an existing pretrained base, not allocating an Adam optimizer for billions of new weights. The tiny checkpoint only demonstrates the mechanics; its quality is not competitive.

## How we define “compete”

We will report task-specific results only after running the same frozen test set, prompt format, decoding settings, and scoring rule on both systems. A small model may win on private/domain-specific tasks when the right documents and tools are available; it may lose badly on broad knowledge, long reasoning, or agentic coding. We do not claim that RAG or fine-tuning automatically beats Mythos.

Default direction: a **general-purpose local assistant**, because the goal is broad capability rather than a single specialty. Treat “8 GB RAM” as 8 GB of total system memory and CPU-first until hardware says otherwise; that is the conservative interpretation. Start from a small licensed instruct model, establish a reproducible general-purpose baseline, then improve reasoning, coding, multilingual behavior, and tool use without sacrificing the core baseline. A scoped domain specialization can be an optional later track, not a prerequisite. Every result should include the exact model/base, quantization, hardware, context length, data split, decoding settings, score, and runtime/memory measurements.

## Research path from `build-your-own-x`

The linked repository is a tutorial index, not model code. Its AI-model section points to:

1. [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) — GPT fundamentals, tokenization, training, and instruction tuning.
2. [reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch) — inference-time scaling, GRPO, and distillation.
3. [RAG from scratch](https://github.com/langchain-ai/rag-from-scratch) and an [LLM evaluation harness tutorial](https://machinelearningmastery.com/building-a-custom-llm-evaluation-harness-in-python-from-scratch/).

Anvil uses those as a learning route, then adds the practical memory, fine-tuning, retrieval, serving, and evaluation scaffolding described above.

## Next milestones

- [x] Research note with limits, sources, and a practical 8 GB plan.
- [x] Educational Transformer, BPE, tiny CPU demo, and memory calculator.
- [x] Black-box teacher-example generation and response-only LoRA/QLoRA script.
- [x] RAG baseline, safe calculator tool, API bridge, smoke-test evaluator, unit tests.
- [ ] Run a supported base model and QLoRA pilot on target 8 GB hardware; log peak RAM/VRAM.
- [ ] Build a domain-specific, deduplicated and licensed dataset; reserve an untouched test set.
- [ ] Compare base vs adapter vs adapter+RAG using task-appropriate metrics and independent review.
- [ ] Only after reproducible wins, merge/export and publish a quantized artifact with its model card and licences.
- [ ] Add optimized inference/KV cache, white-box KL distillation, and verifiable-reward RL only when there is hardware and test coverage.

## License and model weights

Anvil's code is MIT-licensed. Model weights, datasets, and teacher outputs have their own licenses/terms; verify those separately and preserve attribution. The project currently distributes **no model weights**.
