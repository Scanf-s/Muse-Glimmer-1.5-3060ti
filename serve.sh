#!/usr/bin/env bash
set -euo pipefail

base_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 -m glimmer serve --assets "$base_dir" \
  --quant gsq-rco-7950m --context 16384 --gpu-layers all --fit off \
  --kv-cache-type q8_0 --load-mode none --batch-size 256 --microbatch-size 256 \
  --threads 6 --reasoning-effort low "$@"
