import argparse
import json
from pathlib import Path
import subprocess

from .assets import DEFAULT_QUANT, QUANT_NAMES, setup
from .bench import format_report, run_benchmark
from .context_check import context_check
from .eval_suite import format_eval_report, run_eval_suite
from .server import (
    FIT_MODES,
    FLASH_ATTN_MODES,
    KV_CACHE_TYPES,
    LAZY_MODES,
    LOAD_MODES,
    REASONING_EFFORTS,
    LocalServer,
    launch,
)


DEFAULT_ASSETS = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description='Serve and benchmark Muse Glimmer 1.5 30B Uncensored.')
    commands = parser.add_subparsers(dest='command', required=True)

    install = commands.add_parser('setup', help='Download and verify the CUDA runtime and GGUF files')
    install.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    install.add_argument('--quant', choices=QUANT_NAMES, default=DEFAULT_QUANT,
                         help=f'Uncensored quant to download (default: {DEFAULT_QUANT})')
    install.add_argument('--all-quants', action='store_true',
                         help='Download all pinned Uncensored quants')
    install.add_argument('--dflash', action='store_true',
                         help='Also download the Q4_0 DFlash-2 draft GGUF')
    install.add_argument('--verify', action='store_true',
                         help='Recompute SHA-256 checksums even when a cached result matches')

    serve = commands.add_parser('serve', help='Start the loopback chat server')
    serve.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    serve.add_argument('--quant', choices=QUANT_NAMES, default=DEFAULT_QUANT,
                       help=f'Uncensored quant to serve (default: {DEFAULT_QUANT})')
    serve.add_argument('--context', type=int, default=16384)
    serve.add_argument('--gpu-layers', default='auto',
                       help='Number of layers on GPU, auto, or all (default: auto)')
    serve.add_argument('--batch-size', type=int, default=512,
                       help='Maximum logical batch size in tokens (default: 512)')
    serve.add_argument('--microbatch-size', type=int, default=256,
                       help='Maximum physical batch size in tokens (default: 256)')
    serve.add_argument('--threads', type=int, default=6,
                       help='CPU threads for generation and prompt processing (default: 6)')
    serve.add_argument('--dflash', action='store_true',
                       help='Enable DFlash-2 speculative decoding')
    serve.add_argument('--dflash-draft-tokens', type=int, default=15,
                       help='Max speculative tokens drafted per step with --dflash (default: 15)')
    serve.add_argument('--dflash-gpu-layers', default='all',
                       help='GPU layers for the DFlash-2 draft model (default: all)')
    serve.add_argument('--load-mode', choices=LOAD_MODES, default='mmap',
                       help='Model loading mode (default: mmap, use none for CPU weight repacking)')
    serve.add_argument('--lazy-mode', choices=LAZY_MODES, default=None,
                       help='On-demand reading of large tensors (default: off with --load-mode none)')
    serve.add_argument('--no-repack', action='store_true',
                       help='Disable CPU weight repacking to reduce RAM overhead')
    serve.add_argument('--kv-cache-type', choices=KV_CACHE_TYPES, default=None,
                       help='Quantization type for both K and V caches (default: llama-server f16)')
    serve.add_argument('--flash-attn', choices=FLASH_ATTN_MODES, default='on',
                       help='Flash attention mode (default: on)')
    serve.add_argument('--fit', choices=FIT_MODES, default=None,
                       help='Override llama-server automatic memory fitting')
    serve.add_argument('--fit-target', type=int, default=None,
                       help='Free VRAM margin in MiB when --fit on is active')
    serve.add_argument('--reasoning-effort', choices=REASONING_EFFORTS, default='low',
                       help='Reasoning effort level (default: low)')

    check = commands.add_parser('context-check', help='Run a four-turn recall check past 4K tokens')
    check.add_argument('--ack-max-tokens', type=int, default=192)
    check.add_argument('--final-max-tokens', type=int, default=768)

    bench = commands.add_parser('bench', help='Measure tok/s, TTFT, VRAM, and tool calling')
    bench.add_argument('--runs', type=int, default=3, help='Number of timed runs (default: 3)')
    bench.add_argument('--warmup', type=int, default=1, help='Number of warmup runs (default: 1)')
    bench.add_argument('--max-tokens', type=int, default=128, help='Max tokens per run (default: 128)')
    bench.add_argument('--skip-tool-check', action='store_true',
                       help='Skip the OpenAI tool-calling smoke check')
    bench.add_argument('--json', action='store_true', dest='as_json',
                       help='Print raw JSON metrics instead of a formatted table')

    evaluate = commands.add_parser('eval', help='Run local tool, EvalPlus code, and agent suites')
    evaluate.add_argument('--tests', nargs='+', choices=('tools', 'code', 'agent'),
                          default=['tools', 'code', 'agent'])
    evaluate.add_argument('--max-tokens', type=int, default=768)
    evaluate.add_argument('--effort', choices=REASONING_EFFORTS, default='low')
    evaluate.add_argument('--docker-image', default='aider-benchmark')
    evaluate.add_argument('--json', action='store_true', dest='as_json')

    for command in (serve, check, bench, evaluate):
        command.add_argument('--host', default='127.0.0.1',
                             help='Server address (default: 127.0.0.1, loopback only)')
        command.add_argument('--port', type=int, default=8080)
        command.add_argument('--model', default='glimmer')
    args = parser.parse_args()

    try:
        if args.command == 'setup':
            setup(
                args.assets.resolve(),
                quant=args.quant,
                all_quants=args.all_quants,
                dflash=args.dflash,
                verify=args.verify,
            )
        elif args.command == 'serve':
            launch(
                args.assets.resolve(),
                args.context,
                args.port,
                args.gpu_layers,
                args.model,
                quant=args.quant,
                batch_size=args.batch_size,
                microbatch_size=args.microbatch_size,
                threads=args.threads,
                dflash=args.dflash,
                dflash_draft_tokens=args.dflash_draft_tokens,
                dflash_gpu_layers=args.dflash_gpu_layers,
                load_mode=args.load_mode,
                lazy_mode=args.lazy_mode,
                no_repack=args.no_repack,
                kv_cache_type=args.kv_cache_type,
                flash_attn=args.flash_attn,
                fit=args.fit,
                fit_target=args.fit_target,
                reasoning_effort=args.reasoning_effort,
                host=args.host,
            )
        elif args.command == 'bench':
            report = run_benchmark(
                LocalServer(args.port, args.model, args.host),
                runs=args.runs,
                warmup=args.warmup,
                max_tokens=args.max_tokens,
                skip_tool_check=args.skip_tool_check,
            )
            print(json.dumps(report, indent=2) if args.as_json else format_report(report))
        elif args.command == 'eval':
            report = run_eval_suite(
                LocalServer(args.port, args.model, args.host),
                tests=tuple(args.tests),
                max_tokens=args.max_tokens,
                effort=args.effort,
                image=args.docker_image,
            )
            print(json.dumps(report, indent=2) if args.as_json else format_eval_report(report))
        else:
            context_check(
                LocalServer(args.port, args.model, args.host),
                ack_max_tokens=args.ack_max_tokens,
                final_max_tokens=args.final_max_tokens,
            )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
