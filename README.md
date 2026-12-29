# Muse-Glimmer-1.5-3060ti

Run and benchmark **AtomicChat Muse-Glimmer-1.5-30B Uncensored** locally with `llama.cpp` (`b13793`) and the `glimmer` Python CLI on an NVIDIA RTX 3060 Ti (8 GiB VRAM).

## Supported Uncensored Quants

All pinned main GGUF files come from [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2) and include the baked rank-1 refusal edit (do not attach the standalone LoRA).

- `rco-7460m`: `RCO-7460M-IQ2_XXS_RXS` (7.46 GB)
- `gsq-rco-7950m`: `GSQ-RCO-7950M-IQ2_XXS_S` (7.95 GB)
- `rco-10650m`: `RCO-10650M-IQ3_S_RCO` (10.65 GB)
- `q4-k-m`: `Q4_K_M` (16.94 GB)
- Optional DFlash-2 drafter (`--dflash`): `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (1.57 GB)

## Quick Start

```bash
python3 -m glimmer setup --quant gsq-rco-7950m
python3 -m glimmer serve --quant gsq-rco-7950m
python3 -m glimmer bench --max-tokens 128
python3 -m glimmer context-check
python3 -m glimmer eval
```

Full RTX 3060 Ti serving profiles and benchmark results are being measured and will be documented here and in `docs/results.md`.
