"""Unit tests for verified downloads, checksum caching, and runtime extraction."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

from glimmer import assets
from glimmer.assets import (
    DEFAULT_QUANT,
    Download,
    download_file,
    extract_runtime,
    file_identity,
    model_for_quant,
    setup,
    verify_file,
)


PAYLOAD = b'glimmer test payload\n'
FIVE_SECONDS_NS = 5_000_000_000


def make_download(payload: bytes = PAYLOAD) -> Download:
    return Download(
        'models/test.gguf',
        'https://example.invalid/test.gguf',
        len(payload),
        hashlib.sha256(payload).hexdigest(),
    )


def fake_curl(payload: bytes) -> Mock:
    def write_output(args, check):
        Path(args[args.index('--output') + 1]).write_bytes(payload)
    return Mock(side_effect=write_output)


def move_mtime(path: Path, offset_ns: int = FIVE_SECONDS_NS) -> None:
    # Five seconds exceeds timestamp granularity on common filesystems.
    status = path.stat()
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + offset_ns))


class AssetTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.download = make_download()
        self.path = self.root / self.download.path
        self.partial = self.path.with_name(self.path.name + '.part')
        self.record = self.path.with_name(self.path.name + '.verified')
        self.output = StringIO()
        self.errors = StringIO()
        streams = ExitStack()
        streams.enter_context(redirect_stdout(self.output))
        streams.enter_context(redirect_stderr(self.errors))
        self.addCleanup(streams.close)

    def download_once(self) -> None:
        with patch('glimmer.assets.subprocess.run', fake_curl(PAYLOAD)):
            download_file(self.root, self.download)

    def count_hashes(self, **options) -> int:
        with patch('glimmer.assets.file_digest', wraps=hashlib.file_digest) as digest:
            download_file(self.root, self.download, **options)
        return digest.call_count

    def read_record(self) -> dict:
        return json.loads(self.record.read_text())

    def test_verify_file_reports_size_and_checksum_errors(self) -> None:
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b'abc')
        with self.assertRaisesRegex(ValueError, rf'expected {len(PAYLOAD)} bytes, found 3'):
            verify_file(self.path, self.download)
        self.path.write_bytes(b'x' * len(PAYLOAD))
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            verify_file(self.path, self.download)

    def test_download_saves_and_reuses_checksum_cache(self) -> None:
        self.download_once()
        self.assertEqual(self.path.read_bytes(), PAYLOAD)
        self.assertEqual(
            self.read_record(),
            {**file_identity(self.path.stat()), 'sha256': self.download.sha256},
        )
        with patch('glimmer.assets.subprocess.run') as curl:
            self.assertEqual(self.count_hashes(), 0)
        curl.assert_not_called()
        self.assertEqual(self.count_hashes(verify=True), 1)

    def test_changed_file_invalidates_cache_and_fails_verification(self) -> None:
        self.download_once()
        self.path.write_bytes(b'Z' * len(PAYLOAD))
        move_mtime(self.path)
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            download_file(self.root, self.download)
        self.assertFalse(self.record.exists())

    def test_oversized_partial_fails_before_curl(self) -> None:
        self.partial.parent.mkdir(parents=True)
        self.partial.write_bytes(PAYLOAD + b'extra')
        with patch('glimmer.assets.subprocess.run') as curl:
            with self.assertRaisesRegex(ValueError, 'larger than expected'):
                download_file(self.root, self.download)
        curl.assert_not_called()

    def test_setup_downloads_selected_quant_and_optional_dflash(self) -> None:
        with (
            patch('glimmer.assets.download_file') as download,
            patch('glimmer.assets.extract_runtime'),
        ):
            setup(self.root, quant='q4-k-m', dflash=True)
        files = [call.args[1] for call in download.call_args_list]
        self.assertEqual(files, [*assets.ARCHIVES, assets.QUANT_MODELS['q4-k-m'], assets.DFLASH_DRAFT])

    def test_setup_all_quants_downloads_every_pinned_quant(self) -> None:
        with (
            patch('glimmer.assets.download_file') as download,
            patch('glimmer.assets.extract_runtime'),
        ):
            setup(self.root, all_quants=True, dflash=True, verify=True)
        files = [call.args[1] for call in download.call_args_list]
        self.assertEqual(
            files,
            [*assets.ARCHIVES, *assets.QUANT_MODELS.values(), assets.DFLASH_DRAFT],
        )
        self.assertTrue(all(call.kwargs == {'verify': True} for call in download.call_args_list))

    def test_unknown_quant_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, '--quant must be one of'):
            model_for_quant('unknown')
        self.assertIn(DEFAULT_QUANT, assets.QUANT_MODELS)


class ExtractRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def make_archive(self, member: str) -> Path:
        source = self.root / 'source'
        (source / member).parent.mkdir(parents=True, exist_ok=True)
        (source / member).write_text('binary\n')
        archive = self.root / 'runtime.tar.gz'
        top = member.split('/')[0]
        with tarfile.open(archive, 'w:gz') as contents:
            contents.add(source / top, arcname=top)
        return archive

    def test_extract_runtime_handles_nested_and_flat_archives(self) -> None:
        nested = self.make_archive('llama-test/llama-server')
        runtime = self.root / 'runtime'
        extract_runtime(nested, runtime, 'llama-test', 'llama-server')
        self.assertTrue((runtime / 'llama-test' / 'llama-server').is_file())

        flat = self.make_archive('libcudart.so.12')
        extract_runtime(flat, runtime, 'cudart-test', 'libcudart.so.12')
        self.assertTrue((runtime / 'cudart-test' / 'libcudart.so.12').is_file())

    def test_extract_runtime_rejects_missing_entry(self) -> None:
        archive = self.make_archive('llama-test/other-file')
        runtime = self.root / 'runtime'
        with self.assertRaisesRegex(ValueError, 'does not contain llama-test/llama-server'):
            extract_runtime(archive, runtime, 'llama-test', 'llama-server')


if __name__ == '__main__':
    unittest.main()
