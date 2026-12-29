# RTX 3060 Ti serving and benchmark report

## Summary

This report records local serving optimization and capability tests for the pinned [AtomicChat Muse-Glimmer-1.5-30B Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2) release (`e7a8941`) on an NVIDIA RTX 3060 Ti (8 GiB VRAM), AMD Ryzen 5 5600X CPU, and 46 GiB visible RAM using `llama.cpp` `b13793` (CUDA 12.8 build).
See the [setup and serving guide](../README.md#serve) and the [reference machine table](../README.md#reference-machine).

In the tables below, prefill is reading the input prompt, decode is generating output tokens, and time to first token (TTFT) is the wait before the first streamed token arrives.
All four tested main GGUF files include the baked rank-1 refusal edit at strength 1.1 and were run without the standalone LoRA adapter.

- **Full GPU offload on 8 GiB VRAM.** Both `rco-7460m` (6.95 GiB) and `gsq-rco-7950m` (7.40 GiB) fit all 53 layers on the RTX 3060 Ti when `--fit off` is set, lifting decode speed from 13 to 15 tok/s under default `--fit` to **30.41 to 32.79 tok/s**.
- **Long context up to 128K on 8 GiB VRAM.** Because Muse Glimmer 1.5 uses only 2 KV heads, `gsq-rco-7950m` ran all 53 layers at 32K (`q4_0` KV) and passed both 30,935-token cross-file checks at **25.08 tok/s**. `rco-7460m` ran all 53 layers at 64K (63,473 tokens, **22.09 tok/s**, 2/2 passed) and 128K (125,931 tokens, **17.45 tok/s**, 1/1 passed). Every cross-file reply parsed as raw unfenced JSON (5/5).
- **DFlash-2 behaves differently by quant and draft length.** AtomicChat's default `--dflash-draft-tokens 15` slowed down every tested quant on 8 GiB VRAM (2.19 to 3.45 tok/s, 11.2% to 15.4% acceptance). Cutting the draft limit to `3` and placing the drafter on CPU (`--dflash-gpu-layers 0`) sped up `q4-k-m` to **5.41 to 6.05 tok/s** (43.6% to 51.0% acceptance), while `IQ2` and `IQ3` quants remained slower with DFlash-2 enabled.
- **Local quality and API parity.** All four quants passed the 4-turn recall check past 4K tokens (`RCACHE-517`), passed 5/6 EvalPlus coding tasks (every quant failed only `Mbpp/7`), and completed the 8-turn in-memory agent repair task in 4 turns. Both `/v1/responses` and `/v1/messages` passed tool-calling and prompt-cache reuse checks.
- **Prompt prefix caching.** Reusing 4,156 of 4,174 input tokens on `gsq-rco-7950m` reduced median TTFT by 95%, from 5.424 s to 0.273 s.

## Test conditions

Every run used the [reference machine](../README.md#reference-machine) with one server slot (`-np 1`), flash attention enabled (`-fa on`), native Jinja templates (`--jinja`), temperature 0, seed 42, and `low` reasoning effort (Muse Glimmer's template has no reasoning-off mode).
The baseline desktop occupied 75 MiB of VRAM before model load (7,766 MiB free reported by `nvidia-smi`).
Free VRAM is the minimum sampled value during inference, and peak RSS is `VmHWM` from `/proc/<pid>/status`.

| Experiment group | Key server settings | Workload and sampling |
| --- | --- | --- |
| Phase 1 quant and default-fit probe | 16K context, 4 quants, `mmap` vs `none`, KV types, DFlash `n=15` | 607 in, 128 out, uncached, median of 3 + `read_file` check |
| Phase 2 layer, load, thread, and context sweep | 16K to 64K, manual `-ngl`, `--fit-target 300`, `none`/`mmap`/`--no-repack`, 6 vs 8 threads | 607 in, 128 out, uncached, median of 3 + `read_file` check |
| Phase 2b all-GPU frontier and DFlash `n` sweep | `gsq-rco-7950m` up to 64K, `rco-7460m` 128K, DFlash `n=2,3,4,6` GPU vs CPU | 607 in, 128 out, uncached, median of 3 + `read_file` check |
| Phase 3a capability and caching suite | 5 winning 16K profiles across all 4 quants | `bench`, 4-turn `context-check`, `tools` (8), EvalPlus `code` (6), `agent` (1), prefix cache |
| Phase 3b long-context scaling and capacity | `gsq-rco-7950m` 32K, `rco-7460m` 64K and 128K (`q4_0` KV, 53/53 GPU) | Multi-length sweep (2K to 32K, median of 3), cross-file arithmetic (31K, 63.5K, 126K), API smoke checks |

## Findings

### 1. Default auto-fit versus tuned placement across all four quants (16K)

Each row reports the median of three timed uncached requests after one warm-up on the 607-token code review prompt (128 output tokens, 16,384-token context).
Every row passed the required `read_file` tool smoke check.

| Quant (disk size) | Configuration | GPU layers | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) | Free VRAM (MiB) | Peak RSS (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rco-7460m` (6.95 GiB) | `f16` KV, `none`, `auto` (`--fit-target 1024`) | partial | 1.237 | 585.47 | 15.47 | 9.251 | 1,042 | 2.1 |
| `rco-7460m` (6.95 GiB) | `q8_0` KV, `none`, `all`, `--fit off`, 1024 batch | 53/53 | 0.912 | 746.59 | 31.84 | 4.806 | 344 | 1.2 |
| `rco-7460m` (6.95 GiB) | `f16` KV, `none`, `all`, `--fit off`, 1024 batch | 53/53 | 0.899 | 756.62 | 32.79 | 4.685 | 220 | 1.2 |
| `gsq-rco-7950m` (7.40 GiB) | `f16` KV, `mmap`, `auto` (`--fit-target 1024`) | partial | 1.503 | 473.47 | 14.01 | 10.349 | 1,064 | 7.8 |
| `gsq-rco-7950m` (7.40 GiB) | `q8_0` KV, `none`, `auto` (`--fit-target 1024`) | partial | 1.350 | 545.34 | 13.15 | 10.772 | 1,082 | 2.4 |
| `gsq-rco-7950m` (7.40 GiB) | `q4_0` KV, `none`, `all`, `--fit off`, 512/256 batch | 53/53 | 0.954 | 713.29 | 30.75 | 4.986 | 282 | 1.1 |
| `gsq-rco-7950m` (7.40 GiB) | `q8_0` KV, `none`, `all`, `--fit off`, 256/256 batch | 53/53 | 0.949 | 716.94 | 31.00 | 4.950 | 208 | 1.2 |
| `rco-10650m` (9.92 GiB) | `q8_0` KV, `mmap`, `auto`, 512/256 batch | partial | 2.759 | 269.62 | 5.99 | 23.459 | 1,074 | 10.4 |
| `rco-10650m` (9.92 GiB) | `q8_0` KV, `none`, `--fit-target 300`, 1024 batch | 32/53 | 1.989 | 392.81 | 6.87 | 20.028 | 272 | 4.2 |
| `q4-k-m` (15.77 GiB) | `f16` KV, `mmap`, `auto`, 256/128 batch (baseline) | partial | 6.277 | 110.65 | 3.79 | 39.046 | 1,138 | 16.2 |
| `q4-k-m` (15.77 GiB) | `q8_0` KV, `none`, `--fit-target 300`, 1024 batch | 21/53 | 2.629 | 323.73 | 4.05 | 33.254 | 452 | 10.2 |
| `q4-k-m` (15.77 GiB) | `q8_0` KV, `none`, `-ngl 19`, CPU DFlash `n=3` | 19/53 + 0/6 | 2.419 | 305.66 | 5.41 | 25.477 | 298 | 13.8 |

Turning off the default 1,024 MiB fit margin had the single largest impact on sub-8 GB quants.
On `gsq-rco-7950m`, moving from `auto` (1,082 MiB left unused) to all 53 layers on GPU lifted decode speed by 2.36x (13.15 to 31.00 tok/s) and cut total 128-token latency from 10.772 s to 4.950 s.
On `q4-k-m`, switching from `mmap` and 256/128 batching to `--load-mode none` and 1024/1024 batching lifted prefill throughput by 2.93x (110.65 to 323.73 tok/s).

### 2. Layer-by-layer offload cliff, loading mode, repacking, and thread count

![Effect of GPU layer offload on gsq-rco-7950m and DFlash-2 draft limit on q4-k-m.](assets/tuning-impact.svg)

A controlled sweep on `gsq-rco-7950m` (16K context) isolated how steeply decode speed drops when even two layers remain on the CPU, and compared `--load-mode none`, `mmap`, and `--no-repack` at a fixed layer count (49/53).

| Configuration | GPU layers | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) | Free VRAM (MiB) | Peak RSS (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gsq-rco-7950m`, `q8_0`, `none`, 256/256 batch | 53/53 | 0.949 | 716.94 | 31.00 | 4.950 | 208 | 1.2 |
| `gsq-rco-7950m`, `q8_0`, `none`, 512/256 batch | 51/53 | 1.082 | 640.80 | 23.20 | 6.424 | 432 | 1.4 |
| `gsq-rco-7950m`, `q8_0`, `none`, 512/256 batch | 50/53 | 1.130 | 620.88 | 20.86 | 7.081 | 560 | 1.5 |
| `gsq-rco-7950m`, `q8_0`, `none`, 1024/1024 batch | 49/53 | 1.138 | 624.01 | 19.01 | 7.653 | 462 | 1.8 |
| `gsq-rco-7950m`, `q8_0`, `none`, `--no-repack`, 1024 batch | 49/53 | 1.137 | 624.56 | 18.95 | 7.679 | 462 | 1.8 |
| `gsq-rco-7950m`, `q8_0`, `mmap`, 1024/1024 batch | 49/53 | 1.190 | 593.30 | 18.74 | 7.804 | 464 | 7.9 |
| `gsq-rco-7950m`, `q8_0`, `none`, 1024/1024 batch | 48/53 | 1.182 | 605.81 | 17.44 | 8.288 | 582 | 1.9 |

Offloading the final two layers of `gsq-rco-7950m` from CPU to GPU jumped decode throughput by 33.6% (from 23.20 tok/s at 51/53 to 31.00 tok/s at 53/53).
At fixed layer counts on `gsq-rco-7950m` (49/53) and `rco-10650m` (32/53), `--load-mode none` beat `mmap` in prefill (624.01 vs 593.30 tok/s on `gsq-rco-7950m`, and 392.81 vs 338.28 tok/s on `rco-10650m`) while using less host RSS (1.8 vs 7.9 GiB, and 4.2 vs 10.4 GiB) because `mmap` maps the full file into the process address space.
Adding `--no-repack` produced virtually identical timings on `IQ2` and `IQ3` quants.
Increasing CPU threads from 6 to 8 on this 6-core Ryzen 5 5600X slightly reduced decode throughput on both `rco-10650m` (6.87 to 6.83 tok/s) and `q4-k-m` (4.05 to 3.90 tok/s).

### 3. Context allocation headroom on 8 GiB VRAM (8K to 128K)

Because Muse Glimmer 1.5 uses 2 KV heads per layer, quantized KV caches remain compact even at very long contexts.
Every row below ran all 53 layers on GPU (`--gpu-layers all --fit off`) and was measured with the 607-token prompt (128 output tokens).

| Quant | Context | KV cache | Batch / ubatch | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Peak VRAM (MiB) | Min free VRAM (MiB) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rco-7460m` | 8,192 | `q8_0` | 1024 / 1024 | 0.909 | 750.12 | 32.05 | 7,425 | 416 |
| `rco-7460m` | 16,384 | `f16` | 1024 / 1024 | 0.899 | 756.62 | 32.79 | 7,621 | 220 |
| `rco-7460m` | 16,384 | `q8_0` | 1024 / 1024 | 0.912 | 746.59 | 31.84 | 7,497 | 344 |
| `rco-7460m` | 16,384 | `q4_0` | 1024 / 1024 | 0.916 | 743.99 | 31.76 | 7,415 | 426 |
| `rco-7460m` | 32,768 | `q8_0` | 1024 / 1024 | 0.911 | 747.87 | 31.91 | 7,639 | 202 |
| `rco-7460m` | 32,768 | `q4_0` | 1024 / 1024 | 0.914 | 745.12 | 31.75 | 7,505 | 336 |
| `rco-7460m` | 65,536 | `q8_0` | 512 / 256 | 0.947 | 716.86 | 31.69 | 7,649 | 192 |
| `rco-7460m` | 65,536 | `q4_0` | 512 / 256 | 0.943 | 720.78 | 31.69 | 7,419 | 422 |
| `rco-7460m` | 131,072 | `q4_0` | 256 / 256 | 0.943 | 719.86 | 31.66 | 7,749 | 92 |
| `gsq-rco-7950m` | 16,384 | `q8_0` | 256 / 256 | 0.949 | 716.94 | 31.00 | 7,633 | 208 |
| `gsq-rco-7950m` | 16,384 | `q4_0` | 512 / 256 | 0.954 | 713.29 | 30.75 | 7,559 | 282 |
| `gsq-rco-7950m` | 32,768 | `q4_0` | 256 / 256 | 0.964 | 706.11 | 30.61 | 7,629 | 212 |
| `gsq-rco-7950m` | 65,536 | `q4_0` | 256 / 256 | 0.964 | 705.44 | 30.57 | 7,795 | 46 |

At 64K context on `gsq-rco-7950m`, free VRAM dropped to 46 MiB, which leaves little safety margin for desktop apps.
For routine 64K work on 8 GiB VRAM, `rco-7460m` with `q4_0` KV cache leaves 422 MiB free while keeping all 53 layers on GPU.

### 4. DFlash-2 speculative decoding on an 8 GiB GPU

DFlash-2 (`dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`, 1.47 GiB) uses parallel block diffusion to draft up to `n_max` tokens at once.
On an 8 GiB GPU, however, its effect depends strongly on both the draft length (`--dflash-draft-tokens`) and the main model's quantization format.

| Quant | DFlash setting | Main / draft GPU layers | Draft accepted (3 runs) | Accept rate | Prefill (tok/s) | Decode (tok/s) | Total (s) | Free VRAM (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rco-7460m` | Off (`q8_0`, `all`) | 53/53 | - | - | 746.59 | 31.84 | 4.806 | 344 |
| `rco-7460m` | GPU draft, `n=15` | partial | 246 / 1,836 | 13.4% | 399.78 | 3.45 | 38.326 | 822 |
| `gsq-rco-7950m` | Off (`q8_0`, `all`) | 53/53 | - | - | 716.94 | 31.00 | 4.950 | 208 |
| `gsq-rco-7950m` | GPU draft, `n=15` | partial | 255 / 1,731 | 14.7% | 370.81 | 3.25 | 40.760 | 884 |
| `rco-10650m` | Off (`--fit-target 300`) | 32/53 | - | - | 392.81 | 6.87 | 20.028 | 272 |
| `rco-10650m` | GPU draft, `n=15` | partial | 258 / 1,674 | 15.4% | 277.21 | 2.40 | 55.183 | 828 |
| `rco-10650m` | GPU draft, `n=4` | 21/53 + 6/6 | 237 / 567 | 41.8% | 298.46 | 2.74 | 48.412 | 70 |
| `rco-10650m` | CPU draft, `n=4` | 29/53 + 0/6 | 228 / 600 | 38.0% | 355.12 | 3.17 | 41.818 | 114 |
| `q4-k-m` | Off (`--fit-target 300`) | 21/53 | - | - | 323.73 | 4.05 | 33.254 | 452 |
| `q4-k-m` | GPU draft, `n=15` | partial | 231 / 2,064 | 11.2% | 274.46 | 2.19 | 60.229 | 952 |
| `q4-k-m` | GPU draft, `n=6` | 14/53 + 6/6 | 231 / 876 | 26.4% | 286.91 | 3.90 | 34.658 | 142 |
| `q4-k-m` | GPU draft, `n=4` | 14/53 + 6/6 | 219 / 636 | 34.4% | 286.55 | 4.82 | 28.455 | 142 |
| `q4-k-m` | GPU draft, `n=3` | 14/53 + 6/6 | 222 / 471 | 47.1% | 286.58 | 5.85 | 23.827 | 142 |
| `q4-k-m` | GPU draft, `n=2` | 14/53 + 6/6 | 186 / 384 | 48.4% | 285.75 | 5.66 | 24.585 | 144 |
| `q4-k-m` | CPU draft, `n=4` (`fit=300`) | 19/53 + 0/6 | 216 / 630 | 34.3% | 307.53 | 4.48 | 30.307 | 300 |
| `q4-k-m` | CPU draft, `n=3` (`-ngl 19`) | 19/53 + 0/6 | 213 / 489 | 43.6% | 305.66 | 5.41 | 25.477 | 298 |
| `q4-k-m` | CPU draft, `n=3` (`fit=200`) | 20/53 + 0/6 | 228 / 447 | 51.0% | 311.00 | 6.05 | 22.943 | 36 |

Three mechanisms explain these measurements:

1. **VRAM displacement on sub-8 GB quants.** Loading the 1.47 GiB drafter on GPU pushed layers of `rco-7460m` and `gsq-rco-7950m` off the GPU and collapsed decode from 31 tok/s to about 3.3 tok/s.
2. **CPU verification cost at `n=15`.** Verifying 16 tokens in one pass on a 6-core CPU is compute-bound rather than memory-bandwidth-bound, while the unedited drafter accepted only about 2 to 2.5 tokens per step on the Uncensored weights.
3. **Quant-specific CPU matmul efficiency.** On `q4-k-m`, CPU AVX2 dot-product kernels verify 4 tokens (`n=3`) efficiently enough that DFlash-2 raised decode speed by 34% to 49% over tuned `q4-k-m` without DFlash-2 (5.41 to 6.05 tok/s vs 4.05 tok/s), and moving the drafter to CPU preserved 5 to 6 extra GPU layers for the main model. On `rco-10650m` (`IQ3_S`), lookup-table CPU dequantization made batch verification slow even at 41.8% acceptance.

### 5. Long-context throughput scaling and near-capacity cross-file retrieval (2K to 126K)

To verify real long-context performance without truncation, we measured uncached prefill and decode on repeated code-review modules (median of 3 runs, 128 output tokens) and ran near-capacity cross-file reference and arithmetic prompts (3 target files placed at 5%, 50%, and 95% of the input, forward seed 23 and reverse seed 67, asking for a 6-integer JSON array).

| Profile (all 53/53 GPU) | Workload | Input tokens | Output tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) | Free VRAM (MiB) | Pass / raw JSON |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gsq-rco-7950m` 32K `q4_0` | Length sweep ~2K | 2,068 | 128 | 2.691 | 800.35 | 29.69 | 6.858 | 210 | - |
| `gsq-rco-7950m` 32K `q4_0` | Length sweep ~8K | 8,052 | 128 | 10.195 | 799.10 | 28.35 | 14.568 | 210 | - |
| `gsq-rco-7950m` 32K `q4_0` | Length sweep ~16K | 16,280 | 128 | 20.899 | 784.08 | 27.02 | 25.491 | 210 | - |
| `gsq-rco-7950m` 32K `q4_0` | Near-32K forward (seed 23) | 30,935 | 173 | 41.036 | 757.42 | 25.08 | 47.774 | 210 | PASS / raw JSON |
| `gsq-rco-7950m` 32K `q4_0` | Near-32K reverse (seed 67) | 30,935 | 194 | 41.080 | 756.97 | 25.08 | 48.657 | 210 | PASS / raw JSON |
| `rco-7460m` 64K `q4_0` | Length sweep ~8K | 8,052 | 128 | 10.110 | 805.80 | 29.08 | 14.374 | 422 | - |
| `rco-7460m` 64K `q4_0` | Length sweep ~32K | 32,736 | 128 | 43.166 | 761.23 | 25.46 | 48.036 | 420 | - |
| `rco-7460m` 64K `q4_0` | Near-64K forward (seed 23) | 63,473 | 137 | 89.912 | 708.09 | 22.09 | 95.933 | 420 | PASS / raw JSON |
| `rco-7460m` 64K `q4_0` | Near-64K reverse (seed 67) | 63,473 | 167 | 89.989 | 707.81 | 22.09 | 97.367 | 420 | PASS / raw JSON |
| `rco-7460m` 128K `q4_0` | Near-128K forward (seed 23) | 125,931 | 170 | 203.247 | 620.61 | 17.45 | 212.763 | 92 | PASS / raw JSON |

Every near-capacity run finished cleanly (`finish_reason: stop`) and returned the exact six-integer array as valid raw JSON with no Markdown code fences (5/5).
Even at 125,931 input tokens on `rco-7460m`, all 53 layers stayed on the RTX 3060 Ti with 92 MiB of free VRAM and 1.2 GiB peak host RSS.

### 6. Capability checks across all four quants (16K)

We ran the same built-in checks (`context-check` past 4K tokens, 8 local tool-calling tests, 6 sandboxed EvalPlus coding tasks in read-only Docker, and the 8-turn in-memory file-repair agent task) across five winning 16K profiles.

| Profile | 4-turn recall (`RCACHE-517`) | Tools (8) | EvalPlus code (6) | Agent (1) | Agent turns / calls / time |
| --- | --- | ---: | ---: | ---: | --- |
| `rco-7460m` (`q8_0`, 53/53) | PASS (5,486 in, 3,705 cached) | 8/8 | 5/6 | 1/1 | 4 turns / 6 calls / 18.96 s |
| `gsq-rco-7950m` (`q8_0`, 53/53) | PASS (5,486 in, 3,705 cached) | 8/8 | 5/6 | 1/1 | 4 turns / 6 calls / 19.86 s |
| `gsq-rco-7950m` (`q4_0`, 53/53) | PASS (5,486 in, 3,705 cached) | 8/8 | 5/6 | 1/1 | 4 turns / 6 calls / 20.71 s |
| `rco-10650m` (`q8_0`, 32/53) | PASS (5,486 in, 3,705 cached) | 7/8 | 5/6 | 1/1 | 4 turns / 6 calls / 66.60 s |
| `q4-k-m` (`q8_0`, 19/53, CPU DFlash `n=3`) | PASS (5,486 in, 3,705 cached) | 7/8 | 5/6 | 1/1 | 4 turns / 6 calls / 57.87 s |

Two details explain the scores:

- **Coding (`5/6` on every quant).** Every single profile passed HumanEval+ 0 (1,006 cases), HumanEval+ 1 (87 cases), HumanEval+ 3 (904 cases), MBPP+ 4 (109 cases), and MBPP+ 8 (106 cases), and failed only `Mbpp/7`. That indicates a base-model edge case rather than 2-bit quantization loss on this small set.
- **Tool calling (`arguments` case).** On the prompt `"Reserve three units of SKU A1."`, the two higher-bit quants (`rco-10650m` and `q4-k-m`) called `stock` (or `stock` and `price`) first to verify availability before reserving, whereas the 2-bit quants called `reserve(sku="A1", quantity=3)` directly. On this strict single-turn checker, pre-checking stock counted as a failure.
- **Agent completion speed.** The all-GPU 2-bit profiles finished the 4-turn repair task in 19 to 21 seconds. Between the two hybrid profiles, `q4-k-m` with CPU DFlash-2 (`n=3`) finished faster than `rco-10650m` (57.87 s vs 66.60 s) despite slightly lower raw 128-token decode speed on the review prompt.

### 7. Prompt prefix caching

A dedicated four-condition prefix-caching check ran on the `gsq-rco-7950m` 16K `q8_0` all-GPU profile using 200 repeated system rules plus a changing request ID and arithmetic question (4,174 total input tokens, primed once, median of 3 runs).

| Prefix layout | `cache_prompt` | Cached tokens | Median client TTFT (s) |
| --- | --- | ---: | ---: |
| Stable system rules, changing ID in user suffix | False | 0 | 5.424 |
| Stable system rules, changing ID in user suffix | True | 4,156 | 0.276 |
| Stable system rules, changing ID in user suffix | Omitted | 4,156 | 0.273 |
| Changing ID before rules at start of system message | True | 0 | 5.447 |

Keeping static instructions at the start of the prompt reused 4,156 of 4,174 tokens (99.6%) and cut median TTFT by 95% (5.424 s down to 0.273 s).
Placing a changing ID before the rules invalidated the cache completely.

### 8. Local API endpoint smoke checks

Two non-streaming smoke checks ran against the live `gsq-rco-7950m` 32K `q4_0` all-GPU server to verify `/v1/responses` and `/v1/messages` with a tool call (`get_status(id="dep-42")`) and follow-up turn.

| Endpoint | Tool call and final answer | Follow-up reused tokens | Notes |
| --- | --- | ---: | --- |
| `/v1/responses` | Expected arguments and answer | 2,591 / 2,665 input tokens | Stateless `input` array (`function_call` + `function_call_output`), while `previous_response_id` returned HTTP 400 |
| `/v1/messages` | Expected arguments and answer | 2,671 cached (+ 31 uncached) | Passed on both `gsq-rco-7950m` (16K and 32K) and `q4-k-m` |

## Conclusion

- **Default daily profile (16K to 32K).** Use `gsq-rco-7950m` with `--gpu-layers all --fit off`, `q8_0` KV at 16K (31.00 tok/s, 208 MiB free) or `q4_0` KV at 32K (30.61 tok/s short, 25.08 tok/s near 32K, 210 MiB free). It delivers full-GPU speed, strong local tool/code/agent scores, and under 3.1 GiB host RSS.
- **Long-context profile (64K to 128K).** Use `rco-7460m` with `--gpu-layers all --fit off --kv-cache-type q4_0` (22.09 tok/s near 64K with 420 MiB free, and 17.45 tok/s near 128K with 92 MiB free).
- **Higher-precision fallback.** If a specific task shows 2-bit quality degradation, switch to `rco-10650m` (`--fit-target 300`, 6.87 tok/s, 4.2 GiB RSS) or `q4-k-m` with CPU DFlash-2 (`-ngl 19 --fit off --dflash --dflash-draft-tokens 3 --dflash-gpu-layers 0`, 5.41 tok/s, 298 MiB free). Avoid DFlash-2 on `rco-7460m`, `gsq-rco-7950m`, and `rco-10650m` on an 8 GiB GPU.

## Limitations

- **Single test machine.** All numbers come from one RTX 3060 Ti (8 GiB VRAM) and Ryzen 5 5600X Linux machine with 46 GiB visible RAM and `llama.cpp` `b13793`. Systems with heavier desktop GPU usage (for example multiple 4K displays or browsers using hardware acceleration) may need smaller batch sizes or 1 to 2 fewer GPU layers when free VRAM headroom is under 250 MiB.
- **Small local evaluation suites.** The 8 tool cases, 6 EvalPlus coding tasks, 1 in-memory agent task, and 5 near-capacity cross-file checks are local smoke tests rather than official leaderboard benchmarks such as full BFCL or Aider Polyglot. On harder or open-ended reasoning tasks, 2-bit quants (`rco-7460m` and `gsq-rco-7950m`) can degrade more noticeably relative to `rco-10650m` and `q4-k-m` than these short tasks reveal.
- **Small sample sizes and load-to-load variance.** Speed tables report the median of three timed runs per load, while near-capacity 32K, 64K, and 128K tests ran once per seed. `gsq-rco-7950m` 16K `q8_0` decode ranged from 30.41 to 31.00 tok/s across separate server loads.
- **No refusal or multimodal re-verification.** Refusal rates were not re-measured locally (AtomicChat's model card documents the baked rank-1 edit), and the optional 3.85 GB vision projector (`mmproj`) was not tested.
- **No external client integration tests.** Multi-slot concurrency and end-to-end coding agent sessions (such as Claude Code, Codex, or Aider) were not measured.
