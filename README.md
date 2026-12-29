# Muse-Glimmer-1.5-3060ti

Run **AtomicChat Muse-Glimmer-1.5-30B Uncensored** locally with `llama.cpp` (`b13793`) and the `glimmer` Python CLI.
On an RTX 3060 Ti with 8 GiB of VRAM, the model fits all 53 layers on the GPU with the sub-8 GB RCO quants.
It generated **31.00 to 32.79 tokens per second** on a short prompt, and processed **125,931 input tokens** completely on the GPU with a 128K context window.

Muse Glimmer 1.5 30B is a 28B dense model with 52 transformer blocks and 2 key-value (KV) attention heads.
Because it is dense rather than a sparse Mixture-of-Experts model, keeping layers on the GPU matters far more than on `Qwen4-35B-A3B`.
All pinned main GGUF files include AtomicChat's baked rank-1 refusal-direction edit at strength 1.1, so do not attach the standalone LoRA adapter.

![Memory placement of Muse Glimmer 1.5 30B on an RTX 3060 Ti (8 GiB VRAM), showing the all-GPU --fit off path, the default 1,024 MiB fit guard, and hybrid CPU offload with CPU DFlash-2.](docs/assets/memory-layout.svg)

Sub-8 GB RCO quants fit all 53 layers inside 8 GiB VRAM when `--fit off` is set, while larger quants or default `--fit` spill dense layers to host RAM.

## Which profile fits your task?

The context window must hold both the prompt and the reply.
Time to first token (TTFT) includes reading the input (prefill), and generation speed measures how quickly the answer follows (decode).
Every profile below uses `low` reasoning effort because the Muse chat template does not provide a reasoning-off mode.

![First-token wait and generation speed across the six tested profiles on an RTX 3060 Ti. The table below has the exact values.](docs/assets/profile-comparison.svg)

| Profile | Quant | Input tokens | First token | Generation speed | Min free VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| **16K balanced all-GPU (recommended)** | `gsq-rco-7950m` (`q8_0` KV) | 607 | 0.95 to 0.97 s | 30.41 to 31.00 tok/s | 208 MiB |
| **32K all-GPU for multiple files** | `gsq-rco-7950m` (`q4_0` KV) | 30,935 | 41.04 to 41.08 s | 25.08 tok/s | 210 MiB |
| **64K all-GPU for large prompts** | `rco-7460m` (`q4_0` KV) | 63,473 | 89.91 to 89.99 s | 22.09 tok/s | 420 MiB |
| **128K all-GPU capacity limit** | `rco-7460m` (`q4_0` KV) | 125,931 | 203.25 s | 17.45 tok/s | 92 MiB |
| **16K higher-precision hybrid** | `rco-10650m` (`q8_0` KV) | 607 | 1.99 to 2.00 s | 6.75 to 6.87 tok/s | 272 MiB |
| **16K near-BF16 hybrid + CPU DFlash-2** | `q4-k-m` (`q8_0` KV, `n=3`) | 607 | 2.42 s | 5.41 to 6.05 tok/s | 298 MiB |

All rows above used uncached input (`cache_prompt` set to false).
On the short 607-token prompt, `rco-7460m` with `f16` KV cache reached 32.79 tok/s decode and 756.62 tok/s prefill (220 MiB free VRAM).
If you want slightly more VRAM headroom on `gsq-rco-7950m` at 16K, switching KV cache from `q8_0` to `q4_0` frees 74 MiB more VRAM (282 MiB free) at 30.35 to 30.75 tok/s decode.

**Turn off automatic fitting (`--fit off`) for full GPU offload.** By default, `llama-server` reserves 1,024 MiB of free VRAM (`--fit-target 1024`) and pushes several layers to system RAM, which cut `gsq-rco-7950m` decode speed from 31.00 tok/s down to 13.15 tok/s.

![Effect of full GPU offload on gsq-rco-7950m (13.2 to 31.0 tok/s) and DFlash-2 draft limit on q4-k-m (2.19 at n=15 up to 6.05 tok/s at CPU n=3).](docs/assets/tuning-impact.svg)

Offloading the final two layers of `gsq-rco-7950m` lifted decode by 34%, and lowering DFlash-2 from `n=15` to `n=3` on CPU turned a slowdown into a 34% to 49% speedup on `q4-k-m`.

**Keep shared instructions first for repeated requests.** In a 4,174-token prefix-caching test on `gsq-rco-7950m`, reusing 4,156 cached tokens cut median TTFT by 95%, from 5.424 s to 0.273 s. Putting a changing request ID at the start of the system prompt prevented cache reuse.

## Prerequisites

- **OS and GPU.** Linux x86-64 with an NVIDIA GPU (8 GiB VRAM or more) and an NVIDIA CUDA driver compatible with CUDA 12.8.
- **Host RAM.** Full-GPU profiles (`rco-7460m` and `gsq-rco-7950m`) used 1.1 to 3.1 GiB peak RSS. Hybrid profiles with `--load-mode none` reached 4.9 GiB (`rco-10650m`) and 13.8 GiB (`q4-k-m` with CPU DFlash-2). On machines with less RAM, keep `--load-mode mmap`.
- **Tools.** Python 3.12 or newer (no third-party packages required) and `curl`. Optional local coding and agent evaluations (`python3 -m glimmer eval`) also use Docker with a local `aider-benchmark` image.
- **Disk space.** About 1.6 GB for the pinned `llama.cpp` `b13793` CUDA 12.8 runtime archives and extracted binaries, plus the quant you choose (`7.46 GB` for `rco-7460m`, `7.95 GB` for `gsq-rco-7950m`, `10.65 GB` for `rco-10650m`, or `16.94 GB` for `q4-k-m`, and `1.57 GB` for the optional DFlash-2 `Q4_0` drafter).

## Setup

Run `setup` from the repository root with the quant you want to serve.

Install the recommended `gsq-rco-7950m` model and the pinned `llama.cpp` `b13793` CUDA 12.8 runtime:

```bash
python3 -m glimmer setup --quant gsq-rco-7950m
```

Other single-quant examples:

```bash
# Fastest all-GPU quant (supports 64K and 128K on 8 GiB VRAM)
python3 -m glimmer setup --quant rco-7460m

# Higher-precision 3-bit RCO hybrid (~90% BF16 top-1 agreement)
python3 -m glimmer setup --quant rco-10650m

# Near-BF16 Q4_K_M hybrid with the optional DFlash-2 Q4_0 drafter
python3 -m glimmer setup --quant q4-k-m --dflash
```

Use `--all-quants --dflash` to download every pinned model at once.
`setup` resumes interrupted downloads and verifies every SHA-256 checksum before moving files into `downloads/`, `runtime/`, and `models/`.
Add `--verify` to recompute checksums instead of using cached verification records.

## Serve

Every command below starts `llama-server` on `http://127.0.0.1:8080` with a web chat UI, an OpenAI-compatible API at `http://127.0.0.1:8080/v1`, `/v1/responses`, `/v1/messages`, model ID `glimmer`, and native Jinja tool calling.
Pass `--assets /path/to/assets`, `--host`, or `--port` to reuse downloaded files or change the listen address.

### 16K balanced all-GPU (recommended)

Loads all 53 layers of `gsq-rco-7950m` on the GPU with `q8_0` KV cache (`30.41 to 31.00 tok/s` decode, `208 MiB` free VRAM).
You can also run `./serve.sh` to launch this profile directly.

```bash
python3 -m glimmer serve --quant gsq-rco-7950m --context 16384 \
  --gpu-layers all --fit off --kv-cache-type q8_0 --load-mode none \
  --batch-size 256 --microbatch-size 256 --threads 6 --reasoning-effort low
```

For slightly higher VRAM headroom (`282 MiB` free), switch to `--kv-cache-type q4_0 --batch-size 512 --microbatch-size 256`.

### 32K all-GPU for multiple files

Keeps all 53 layers of `gsq-rco-7950m` on the GPU up to 32K tokens (`25.08 tok/s` decode at 30,935 input tokens, `210 MiB` free VRAM).

```bash
python3 -m glimmer serve --quant gsq-rco-7950m --context 32768 \
  --gpu-layers all --fit off --kv-cache-type q4_0 --load-mode none \
  --batch-size 256 --microbatch-size 256 --threads 6 --reasoning-effort low
```

### 64K and 128K all-GPU (`rco-7460m`)

Use `rco-7460m` when you need 64K or 128K context completely on an 8 GiB GPU.
The 64K profile leaves `420 MiB` of free VRAM (`22.09 tok/s` decode at 63,473 input tokens).

```bash
python3 -m glimmer serve --quant rco-7460m --context 65536 \
  --gpu-layers all --fit off --kv-cache-type q4_0 --load-mode none \
  --batch-size 512 --microbatch-size 256 --threads 6 --reasoning-effort low
```

For 128K (`131072` tokens), use `--batch-size 256 --microbatch-size 256` and expect tight VRAM headroom (`92 MiB` free on a quiet Linux desktop).

```bash
python3 -m glimmer serve --quant rco-7460m --context 131072 \
  --gpu-layers all --fit off --kv-cache-type q4_0 --load-mode none \
  --batch-size 256 --microbatch-size 256 --threads 6 --reasoning-effort low
```

### Higher-precision hybrid (`rco-10650m` and `q4-k-m`)

When quantization accuracy matters more than interactive speed, `rco-10650m` offloads 32 of 53 layers to the GPU without DFlash-2 (`6.75 to 6.87 tok/s` decode, `272 MiB` free VRAM).

```bash
python3 -m glimmer serve --quant rco-10650m --context 16384 \
  --gpu-layers auto --fit on --fit-target 300 --kv-cache-type q8_0 \
  --load-mode none --batch-size 1024 --microbatch-size 1024 \
  --threads 6 --reasoning-effort low
```

For `q4-k-m`, AtomicChat's default `--dflash-draft-tokens 15` slowed decode to `2.19 tok/s` on an 8 GiB GPU because verifying 16 tokens on CPU is compute-bound.
Reducing the draft limit to `3` and keeping the drafter on CPU (`--dflash-gpu-layers 0`) lifted decode to `5.41 tok/s` at 19 GPU layers (`298 MiB` free VRAM) and `6.05 tok/s` at 20 GPU layers (`36 MiB` free VRAM).

```bash
python3 -m glimmer serve --quant q4-k-m --context 16384 \
  --gpu-layers 19 --fit off --kv-cache-type q8_0 --load-mode none \
  --batch-size 1024 --microbatch-size 1024 --threads 6 --reasoning-effort low \
  --dflash --dflash-draft-tokens 3 --dflash-gpu-layers 0
```

## Quick benchmark and checks

While the server is running, open a second terminal and run the built-in checks.

```bash
# Speed, TTFT, VRAM, and required read_file tool check
python3 -m glimmer bench --max-tokens 128

# Four-turn recall past 4,096 tokens
python3 -m glimmer context-check

# Local tool-calling (8 cases), EvalPlus coding (6 cases in Docker), and 8-turn agent suite
python3 -m glimmer eval
```

`bench` sends a fixed short prompt (607 input tokens under the Muse tokenizer) with `cache_prompt` set to false, runs one warm-up and three timed streaming requests, polls `nvidia-smi` for VRAM usage, and verifies a required `read_file` tool call.
Add `--json` to `bench` or `eval` for raw JSON output.

## Reference machine

| Component | Specification |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM |
| Driver and CUDA | Native NVIDIA driver `595.112.07`, CUDA `13.2` host, CUDA `12.8` runtime |
| CPU | AMD Ryzen 5 5600X, 6 cores, 12 threads (`powersave` governor) |
| Host RAM | 48 GB physical, 46 GiB visible on native Ubuntu |
| OS | Native Ubuntu 24.04.5 LTS x86-64, kernel `7.0.0-44-generic` |
| Runtime | `llama.cpp` `b13793` (`e7cf04479`), Ubuntu x64 CUDA 12.8 build |
| Models | [AtomicChat Muse-Glimmer-1.5-30B Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2) (`e7a8941`), optional `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` |

## Reports and repository layout

- [docs/results.md](docs/results.md) holds the full RTX 3060 Ti serving sweep, DFlash-2 analysis, long-context capacity tests up to 128K, prefix-caching measurements, and local capability results.
- [glimmer/](glimmer/) contains the zero-dependency Python CLI for `setup`, `serve`, `bench`, `context-check`, and `eval`.
- [tests/](tests/) contains the unit test suite (`python3 -m unittest discover -s tests`).
- [serve.sh](serve.sh) launches the recommended 16K all-GPU `gsq-rco-7950m` profile.
