"""Launch llama-server and call its loopback API."""

import json
import os
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener

from .assets import CUDA_DIR, DEFAULT_QUANT, DFLASH_DRAFT, RUNTIME_DIR, model_for_quant


class LocalServer:
    def __init__(self, port: int, model: str, host: str = '127.0.0.1'):
        self.url = f'http://{host}:{port}'
        self.model = model
        self.opener = build_opener(ProxyHandler({}))

    def get(self, path: str, timeout: float = 10) -> dict:
        with self.opener.open(self.url + path, timeout=timeout) as response:
            return json.load(response)

    def post(self, path: str, payload: dict, timeout: float = 600) -> dict:
        request = Request(
            self.url + path,
            json.dumps(payload).encode(),
            {'Content-Type': 'application/json'},
        )
        start = time.monotonic()
        with self.opener.open(request, timeout=timeout) as response:
            result = json.load(response)
        return {'seconds': round(time.monotonic() - start, 3), 'response': result}

    def chat(self, messages: list[dict], max_tokens: int, timeout: float = 600, **options) -> dict:
        payload = {
            'model': self.model,
            'messages': messages,
            'max_tokens': max_tokens,
            'temperature': 0,
            'seed': 42,
            **options,
        }
        return self.post('/v1/chat/completions', payload, timeout=timeout)

    def chat_stream(
        self,
        messages: list[dict],
        max_tokens: int,
        timeout: float = 600,
        **options,
    ) -> dict:
        payload = {
            'model': self.model,
            'messages': messages,
            'max_tokens': max_tokens,
            'temperature': 0,
            'seed': 42,
            'stream': True,
            'stream_options': {'include_usage': True},
            **options,
        }
        request = Request(
            self.url + '/v1/chat/completions',
            json.dumps(payload).encode(),
            {'Content-Type': 'application/json'},
        )
        start = time.monotonic()
        ttft: float | None = None
        content_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        usage: dict = {}
        timings: dict = {}
        finish_reason: str | None = None

        with self.opener.open(request, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.decode('utf-8', errors='replace').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    break
                event = json.loads(data)
                if event.get('usage'):
                    usage = event['usage']
                if event.get('timings'):
                    timings = event['timings']
                choices = event.get('choices') or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get('finish_reason'):
                    finish_reason = choice['finish_reason']
                delta = choice.get('delta') or {}
                content_part = delta.get('content') or ''
                reasoning_part = delta.get('reasoning_content') or ''
                if content_part or reasoning_part or delta.get('tool_calls'):
                    if ttft is None:
                        ttft = time.monotonic() - start
                    if content_part:
                        content_chunks.append(content_part)
                    if reasoning_part:
                        reasoning_chunks.append(reasoning_part)

        total = time.monotonic() - start
        return {
            'seconds': round(total, 3),
            'ttft_seconds': round(ttft if ttft is not None else total, 3),
            'content': ''.join(content_chunks),
            'reasoning_content': ''.join(reasoning_chunks),
            'usage': usage,
            'timings': timings,
            'finish_reason': finish_reason,
        }


LOAD_MODES = ('auto', 'none', 'mmap', 'mlock', 'mmap+mlock')
LAZY_MODES = ('auto', 'on', 'off')
KV_CACHE_TYPES = ('f32', 'f16', 'bf16', 'f8_e4m3', 'q8_0', 'q4_0', 'q4_1', 'iq4_nl', 'q5_0', 'q5_1')
FLASH_ATTN_MODES = ('auto', 'on', 'off')
FIT_MODES = ('on', 'off')
REASONING_EFFORTS = ('low', 'medium', 'high', 'xhigh')


def validate_gpu_layers(value: str, option_name: str) -> None:
    if value in ('auto', 'all'):
        return
    if value.isdigit():
        return
    raise ValueError(f'{option_name} must be auto, all, or a nonnegative integer')


def launch(
    root: Path,
    context: int,
    port: int,
    gpu_layers: str,
    model: str,
    *,
    quant: str = DEFAULT_QUANT,
    batch_size: int = 512,
    microbatch_size: int = 256,
    threads: int = 6,
    dflash: bool = False,
    dflash_draft_tokens: int = 15,
    dflash_gpu_layers: str = 'all',
    load_mode: str = 'mmap',
    lazy_mode: str | None = None,
    no_repack: bool = False,
    kv_cache_type: str | None = None,
    flash_attn: str = 'on',
    fit: str | None = None,
    fit_target: int | None = None,
    reasoning_effort: str = 'low',
    host: str = '127.0.0.1',
) -> None:
    if not host:
        raise ValueError('--host must not be empty')
    if context < 512:
        raise ValueError('--context must be at least 512')
    validate_gpu_layers(gpu_layers, '--gpu-layers')
    validate_gpu_layers(dflash_gpu_layers, '--dflash-gpu-layers')
    if batch_size < 1 or microbatch_size < 1:
        raise ValueError('--batch-size and --microbatch-size must be positive')
    if threads < 1:
        raise ValueError('--threads must be positive')
    if dflash_draft_tokens < 1:
        raise ValueError('--dflash-draft-tokens must be positive')
    if load_mode not in LOAD_MODES:
        raise ValueError(f'--load-mode must be one of: {", ".join(LOAD_MODES)}')
    effective_lazy_mode = ('off' if load_mode == 'none' else 'on') if lazy_mode is None else lazy_mode
    if effective_lazy_mode not in LAZY_MODES:
        raise ValueError(f'--lazy-mode must be one of: {", ".join(LAZY_MODES)}')
    if kv_cache_type is not None and kv_cache_type not in KV_CACHE_TYPES:
        raise ValueError(f'--kv-cache-type must be one of: {", ".join(KV_CACHE_TYPES)}')
    if flash_attn not in FLASH_ATTN_MODES:
        raise ValueError(f'--flash-attn must be one of: {", ".join(FLASH_ATTN_MODES)}')
    if fit is not None and fit not in FIT_MODES:
        raise ValueError(f'--fit must be one of: {", ".join(FIT_MODES)}')
    if fit_target is not None and fit_target < 0:
        raise ValueError('--fit-target must be nonnegative')
    # Muse Glimmer's chat template has no reasoning-off mode and expects an effort level.
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(f'--reasoning-effort must be one of: {", ".join(REASONING_EFFORTS)}')

    model_asset = model_for_quant(quant)
    runtime = root / 'runtime' / RUNTIME_DIR
    cuda = root / 'runtime' / CUDA_DIR
    executable = runtime / 'llama-server'
    required = [executable, cuda / 'libcudart.so.12', root / model_asset.path]
    draft = root / DFLASH_DRAFT.path
    if dflash:
        required.append(draft)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        setup_command = f'python3 -m glimmer setup --quant {quant}'
        if dflash:
            setup_command += ' --dflash'
        raise ValueError(f'Missing assets. Run `{setup_command}` first.\n' + '\n'.join(missing))

    libraries = [str(cuda), str(runtime)]
    wsl = Path('/usr/lib/wsl/lib')
    if wsl.is_dir():
        libraries.append(str(wsl))
    if existing := os.environ.get('LD_LIBRARY_PATH'):
        libraries.append(existing)

    # All main AtomicChat Uncensored GGUF files bake in the refusal edit, so never attach the LoRA.
    args = [
        str(executable), '-m', str(root / model_asset.path),
        '--jinja', '--load-mode', load_mode, '--lazy-mode', effective_lazy_mode,
        '-ngl', gpu_layers,
        '-c', str(context), '-np', '1', '-b', str(batch_size), '-ub', str(microbatch_size),
        '-t', str(threads), '-tb', str(threads),
        '-fa', flash_attn, '--reasoning', 'on', '--reasoning-effort', reasoning_effort,
        '--host', host, '--port', str(port),
        '--alias', model,
    ]
    if no_repack:
        args.append('--no-repack')
    if fit is not None:
        args.extend(['--fit', fit])
    if fit_target is not None:
        args.extend(['--fit-target', str(fit_target)])
    if kv_cache_type is not None:
        args.extend(['-ctk', kv_cache_type, '-ctv', kv_cache_type])
    if dflash:
        args.extend([
            '--spec-type', 'draft-dflash2',
            '--spec-draft-n-max', str(dflash_draft_tokens),
            '--spec-draft-model', str(draft),
            '--spec-draft-ngl', dflash_gpu_layers,
        ])
    os.execve(executable, args, {**os.environ, 'LD_LIBRARY_PATH': os.pathsep.join(libraries)})
