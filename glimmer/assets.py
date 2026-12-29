"""Pinned, checksum-verified model and runtime downloads."""

from contextlib import suppress
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, mkstemp


RELEASE = 'b13793'
RUNTIME_DIR = f'llama-{RELEASE}'
CUDA_DIR = f'cudart-llama-{RELEASE}-bin-ubuntu-cuda-12.8-x64'
MODEL_REVISION = 'e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2'

RELEASE_URL = f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}'
MODEL_URL = (
    'https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/'
    f'resolve/{MODEL_REVISION}'
)


@dataclass(frozen=True)
class Download:
    path: str
    url: str
    size: int
    sha256: str


ARCHIVES = (
    Download(
        'downloads/llama.tar.gz',
        f'{RELEASE_URL}/llama-{RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz',
        244_803_746,
        '6dc99c44ee5772f19ae2b2e52c43df744245bae2df4787f0f38089f4835f53e0',
    ),
    Download(
        'downloads/cudart.tar.gz',
        f'{RELEASE_URL}/{CUDA_DIR}.tar.gz',
        594_379_621,
        '0f477e3b3da71b157ec5946d3652ac9701f1fe2dd4bde301ed4a96bef1550f6d',
    ),
)


def uncensored_model(filename: str, size: int, checksum: str) -> Download:
    return Download(f'models/{filename}', f'{MODEL_URL}/{filename}', size, checksum)


QUANT_MODELS: dict[str, Download] = {
    'rco-7460m': uncensored_model(
        'Muse-Glimmer-1.5-30B-Uncensored-RCO-7460M-IQ2_XXS_RXS.gguf',
        7_459_971_264,
        '2275fae5cdac851d5c3420b20be505d5be8760ab7004cad2e08a12fdd81136d5',
    ),
    'gsq-rco-7950m': uncensored_model(
        'Muse-Glimmer-1.5-30B-Uncensored-GSQ-RCO-7950M-IQ2_XXS_S.gguf',
        7_949_829_568,
        '0caea143a0a77ed5ddce4221e2de6d09802fe788ec6647052108eae297cc15e6',
    ),
    'rco-10650m': uncensored_model(
        'Muse-Glimmer-1.5-30B-Uncensored-RCO-10650M-IQ3_S_RCO.gguf',
        10_649_952_448,
        '4f6695bf45e374ca2115ba8c8c2989314474f6d72f16bd2af273a53f2ddf69f8',
    ),
    'q4-k-m': uncensored_model(
        'Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf',
        16_935_316_192,
        '8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3',
    ),
}

QUANT_NAMES = tuple(QUANT_MODELS)
DEFAULT_QUANT = 'gsq-rco-7950m'

DFLASH_DRAFT = uncensored_model(
    'dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf',
    1_573_620_736,
    'ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a',
)


def model_for_quant(quant: str) -> Download:
    if quant not in QUANT_MODELS:
        raise ValueError(f'--quant must be one of: {", ".join(QUANT_NAMES)}')
    return QUANT_MODELS[quant]


def file_identity(status: os.stat_result) -> dict[str, int]:
    """Return file status fields that change when a file is replaced or rewritten."""
    return {
        'inode': status.st_ino,
        'size': status.st_size,
        'mtime_ns': status.st_mtime_ns,
        'ctime_ns': status.st_ctime_ns,
    }


def verify_file(path: Path, download: Download) -> os.stat_result:
    """Hash the open file and confirm its status stays unchanged during verification."""
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        if before.st_size != download.size:
            raise ValueError(
                f'Unexpected size for {path}: expected {download.size:,} bytes, '
                f'found {before.st_size:,}; move the file aside and run setup again'
            )
        checksum = file_digest(stream, 'sha256').hexdigest()
        after = os.fstat(stream.fileno())
    if file_identity(after) != file_identity(before):
        raise ValueError(f'{path} changed while setup was verifying it; run setup again')
    if checksum != download.sha256:
        raise ValueError(f'Checksum mismatch for {path}; move the file aside and run setup again')
    return before


def checksum_record(path: Path) -> Path:
    return path.with_name(path.name + '.verified')


def has_cached_checksum(path: Path, download: Download) -> bool:
    # File status catches ordinary local changes, and setup --verify always hashes again.
    try:
        record = json.loads(checksum_record(path).read_text())
        current = file_identity(path.stat())
        return (
            record['sha256'] == download.sha256
            and record['size'] == download.size
            and all(record[key] == value for key, value in current.items())
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def discard_checksum(path: Path) -> None:
    try:
        checksum_record(path).unlink(missing_ok=True)
    except OSError as error:
        print(
            f'Warning: could not remove the old checksum result for {path}: {error}',
            file=sys.stderr,
        )


def save_checksum(path: Path, download: Download, status: os.stat_result) -> None:
    record = checksum_record(path)
    contents = json.dumps({**file_identity(status), 'sha256': download.sha256}) + '\n'
    staging: Path | None = None
    try:
        descriptor, name = mkstemp(dir=record.parent, prefix=record.name + '.', suffix='.tmp')
        staging = Path(name)
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(contents)
        staging.replace(record)
    except OSError as error:
        if staging is not None:
            with suppress(OSError):
                staging.unlink()
        # A read-only asset directory only prevents saving the cache because the file is verified.
        print(
            f'Warning: could not save the checksum result for {path}: {error}',
            file=sys.stderr,
        )


def download_file(root: Path, download: Download, *, verify: bool = False) -> Path:
    path = root / download.path
    if path.is_file():
        if not verify and has_cached_checksum(path, download):
            print(f'Verified {download.path} (cached checksum)', flush=True)
            return path
        discard_checksum(path)
        status = verify_file(path, download)
        save_checksum(path, download, status)
        print(f'Verified {download.path}', flush=True)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.part')
    partial_size = partial.stat().st_size if partial.exists() else 0
    if partial_size > download.size:
        raise ValueError(
            f'{partial} is larger than expected ({partial_size:,} bytes, expected '
            f'{download.size:,}); delete it and run setup again'
        )
    if partial_size < download.size:
        print(f'Downloading {download.path}', flush=True)
        subprocess.run(
            [
                'curl', '--fail', '--location', '--retry', '3', '--continue-at', '-',
                '--connect-timeout', '20', '--progress-bar', '--output', str(partial),
                download.url,
            ],
            check=True,
        )
    verified = verify_file(partial, download)
    partial.replace(path)
    installed = path.stat()
    # Renaming updates ctime, so compare only the fields preserved across rename before caching.
    if (installed.st_ino, installed.st_size, installed.st_mtime_ns) != (
        verified.st_ino, verified.st_size, verified.st_mtime_ns
    ):
        raise ValueError(f'{path} changed during setup; move the file aside and run setup again')
    save_checksum(path, download, installed)
    return path


def extract_runtime(archive: Path, runtime_root: Path, directory: str, entry: str) -> None:
    destination = runtime_root / directory
    if (destination / entry).is_file():
        return
    if destination.exists():
        raise ValueError(f'Incomplete runtime at {destination}; move it aside and run setup again')

    runtime_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=runtime_root) as staging:
        with tarfile.open(archive) as contents:
            contents.extractall(staging, filter='data')
        extracted = Path(staging) / directory
        if not (extracted / entry).is_file():
            # Some archives extract libraries directly at top level without a nested directory.
            if (Path(staging) / entry).is_file():
                destination.mkdir(parents=True, exist_ok=True)
                for item in Path(staging).iterdir():
                    item.rename(destination / item.name)
                return
            raise ValueError(f'{archive} does not contain {directory}/{entry}')
        extracted.rename(destination)


def setup(
    root: Path,
    *,
    quant: str = DEFAULT_QUANT,
    all_quants: bool = False,
    dflash: bool = False,
    verify: bool = False,
) -> None:
    models = tuple(QUANT_MODELS.values()) if all_quants else (model_for_quant(quant),)
    runtime_archive, cuda_archive = (download_file(root, item, verify=verify) for item in ARCHIVES)
    extract_runtime(runtime_archive, root / 'runtime', RUNTIME_DIR, 'llama-server')
    extract_runtime(cuda_archive, root / 'runtime', CUDA_DIR, 'libcudart.so.12')
    for model in models:
        download_file(root, model, verify=verify)
    if dflash:
        download_file(root, DFLASH_DRAFT, verify=verify)
