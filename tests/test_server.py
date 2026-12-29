"""Unit tests for the llama-server command line built by glimmer.server."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from glimmer.assets import CUDA_DIR, DEFAULT_QUANT, DFLASH_DRAFT, QUANT_MODELS, RUNTIME_DIR
from glimmer.server import launch


def option(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


class LaunchTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.executable = self.root / 'runtime' / RUNTIME_DIR / 'llama-server'
        required = [
            self.executable,
            self.root / 'runtime' / CUDA_DIR / 'libcudart.so.12',
            *(self.root / item.path for item in QUANT_MODELS.values()),
        ]
        for path in required:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def launch(self, **options) -> tuple[Path, list[str], dict]:
        with patch('glimmer.server.os.execve') as execve:
            launch(self.root, 16384, 8080, 'auto', 'glimmer', **options)
        execve.assert_called_once()
        return execve.call_args.args

    def test_default_arguments(self) -> None:
        executable, args, env = self.launch()
        self.assertEqual(executable, self.executable)
        self.assertEqual(option(args, '-m'), str(self.root / QUANT_MODELS[DEFAULT_QUANT].path))
        self.assertIn('--jinja', args)
        self.assertNotIn('--lora', args)
        self.assertNotIn('--cpu-moe', args)
        self.assertEqual(option(args, '--load-mode'), 'mmap')
        self.assertEqual(option(args, '--lazy-mode'), 'on')
        self.assertEqual(option(args, '-ngl'), 'auto')
        self.assertEqual(option(args, '-c'), '16384')
        self.assertEqual(option(args, '-np'), '1')
        self.assertEqual(option(args, '-b'), '512')
        self.assertEqual(option(args, '-ub'), '256')
        self.assertEqual(option(args, '-t'), '6')
        self.assertEqual(option(args, '-tb'), '6')
        self.assertEqual(option(args, '-fa'), 'on')
        self.assertEqual(option(args, '--reasoning'), 'on')
        self.assertEqual(option(args, '--reasoning-effort'), 'low')
        self.assertEqual(option(args, '--host'), '127.0.0.1')
        self.assertEqual(option(args, '--port'), '8080')
        self.assertEqual(option(args, '--alias'), 'glimmer')
        self.assertNotIn('--spec-type', args)
        self.assertTrue(env['LD_LIBRARY_PATH'].startswith(str(self.root / 'runtime' / CUDA_DIR)))

    def test_tuning_and_dflash_options_are_forwarded(self) -> None:
        draft = self.root / DFLASH_DRAFT.path
        draft.touch()
        _, args, _ = self.launch(
            quant='q4-k-m',
            batch_size=1024,
            microbatch_size=1024,
            threads=8,
            load_mode='none',
            no_repack=True,
            kv_cache_type='q8_0',
            fit='off',
            fit_target=512,
            reasoning_effort='high',
            dflash=True,
            dflash_draft_tokens=12,
            dflash_gpu_layers='all',
            host='172.17.0.1',
        )
        self.assertEqual(option(args, '-m'), str(self.root / QUANT_MODELS['q4-k-m'].path))
        self.assertEqual(option(args, '--load-mode'), 'none')
        self.assertEqual(option(args, '--lazy-mode'), 'off')
        self.assertIn('--no-repack', args)
        self.assertEqual(option(args, '-ctk'), 'q8_0')
        self.assertEqual(option(args, '-ctv'), 'q8_0')
        self.assertEqual(option(args, '--fit'), 'off')
        self.assertEqual(option(args, '--fit-target'), '512')
        self.assertEqual(option(args, '--reasoning-effort'), 'high')
        self.assertEqual(option(args, '--spec-type'), 'draft-dflash2')
        self.assertEqual(option(args, '--spec-draft-n-max'), '12')
        self.assertEqual(option(args, '--spec-draft-model'), str(draft))
        self.assertEqual(option(args, '--spec-draft-ngl'), 'all')
        self.assertEqual(option(args, '--host'), '172.17.0.1')

    def test_missing_draft_suggests_dflash_setup(self) -> None:
        with patch('glimmer.server.os.execve') as execve:
            with self.assertRaisesRegex(ValueError, r'python3 -m glimmer setup --quant rco-7460m --dflash'):
                launch(self.root, 16384, 8080, 'all', 'glimmer', quant='rco-7460m', dflash=True)
        execve.assert_not_called()

    def test_invalid_values_are_rejected(self) -> None:
        cases = [
            ({'threads': 0}, '--threads must be positive'),
            ({'batch_size': 0}, '--batch-size and --microbatch-size must be positive'),
            ({'dflash_draft_tokens': 0}, '--dflash-draft-tokens must be positive'),
            ({'load_mode': 'invalid'}, '--load-mode must be one of'),
            ({'lazy_mode': 'invalid'}, '--lazy-mode must be one of'),
            ({'kv_cache_type': 'int8'}, '--kv-cache-type must be one of'),
            ({'flash_attn': 'yes'}, '--flash-attn must be one of'),
            ({'fit': 'maybe'}, '--fit must be one of'),
            ({'fit_target': -1}, '--fit-target must be nonnegative'),
            ({'reasoning_effort': 'off'}, '--reasoning-effort must be one of'),
            ({'quant': 'missing'}, '--quant must be one of'),
            ({'host': ''}, '--host must not be empty'),
        ]
        for options, message in cases:
            with self.subTest(options=options):
                with patch('glimmer.server.os.execve') as execve:
                    with self.assertRaisesRegex(ValueError, message):
                        launch(self.root, 16384, 8080, 'auto', 'glimmer', **options)
                execve.assert_not_called()


if __name__ == '__main__':
    unittest.main()
