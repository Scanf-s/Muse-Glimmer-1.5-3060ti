"""Unit tests for glimmer CLI argument forwarding."""

from contextlib import redirect_stderr
from io import StringIO
import sys
import unittest
from unittest.mock import patch

from glimmer import __main__ as cli


class MainTests(unittest.TestCase):
    def run_main(self, *args: str) -> None:
        with patch.object(sys, 'argv', ['glimmer', *args]):
            cli.main()

    def test_setup_forwards_quant_and_flags(self) -> None:
        with patch('glimmer.__main__.setup') as setup:
            self.run_main('setup', '--all-quants', '--dflash', '--verify')
        self.assertEqual(
            setup.call_args.kwargs,
            {'quant': 'gsq-rco-7950m', 'all_quants': True, 'dflash': True, 'verify': True},
        )

    def test_serve_forwards_tuning_options(self) -> None:
        with patch('glimmer.__main__.launch') as launch:
            self.run_main(
                'serve', '--quant', 'rco-10650m', '--context', '32768', '--gpu-layers', '40',
                '--batch-size', '1024', '--microbatch-size', '1024', '--threads', '6',
                '--load-mode', 'none', '--lazy-mode', 'off', '--no-repack',
                '--kv-cache-type', 'q8_0', '--flash-attn', 'on', '--fit', 'off',
                '--fit-target', '256', '--reasoning-effort', 'high',
                '--dflash', '--dflash-draft-tokens', '12', '--dflash-gpu-layers', 'all',
                '--host', '172.17.0.1', '--port', '18080',
            )
        self.assertEqual(launch.call_args.args[1:], (32768, 18080, '40', 'glimmer'))
        self.assertEqual(launch.call_args.kwargs, {
            'quant': 'rco-10650m',
            'batch_size': 1024,
            'microbatch_size': 1024,
            'threads': 6,
            'dflash': True,
            'dflash_draft_tokens': 12,
            'dflash_gpu_layers': 'all',
            'load_mode': 'none',
            'lazy_mode': 'off',
            'no_repack': True,
            'kv_cache_type': 'q8_0',
            'flash_attn': 'on',
            'fit': 'off',
            'fit_target': 256,
            'reasoning_effort': 'high',
            'host': '172.17.0.1',
        })

    def test_value_error_exits_with_code_1(self) -> None:
        errors = StringIO()
        with (
            patch('glimmer.__main__.launch', side_effect=ValueError('--threads must be positive')),
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_main('serve', '--threads', '0')
        self.assertEqual(raised.exception.code, 1)
        self.assertIn('--threads must be positive', errors.getvalue())


if __name__ == '__main__':
    unittest.main()
