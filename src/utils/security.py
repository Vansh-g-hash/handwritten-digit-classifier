"""Security helpers: safe ZIP extraction, upload validation, path safety.

These functions implement the defenses described in docs/SECURITY.md:
  * ZIP-slip / path traversal prevention
  * archive bomb / compression-ratio guards
  * nested-archive rejection
  * CSV formula-injection protection
  * image decoding safety (via Pillow's own decompression-bomb guard)
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

# Pillow raises DecompressionBombError above this pixel count by default
# (~89M pixels); we tighten it to something sane for a digit-recognition app.
Image.MAX_IMAGE_PIXELS = 40_000_000

MAX_ZIP_UNCOMPRESSED_BYTES = 200 * 1024 * 1024  # 200 MB total, extracted
MAX_ZIP_MEMBER_BYTES = 20 * 1024 * 1024  # 20 MB per file, extracted
MAX_ZIP_COMPRESSION_RATIO = 100  # reject suspiciously compressible "bomb" members
ALLOWED_ARCHIVE_MEMBER_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class UnsafeArchiveError(ValueError):
    """Raised when a ZIP archive fails a safety check."""


@dataclass
class SafeZipResult:
    extracted_files: list[Path]
    skipped_files: list[str]
    total_bytes: int


def _is_within_directory(directory: Path, target: Path) -> bool:
    try:
        directory = directory.resolve()
        target = target.resolve()
    except OSError:
        return False
    return target == directory or directory in target.parents


def safe_extract_zip(zip_path: Path, destination: Path) -> SafeZipResult:
    """Extract a ZIP archive defensively.

    Rejects: path traversal ("zip-slip"), nested archives, archive bombs
    (via a cap on total extracted size and per-member compression ratio),
    and any member outside the allowed image extensions.
    """
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    skipped: list[str] = []
    total_bytes = 0

    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        if len(infos) > 5000:
            raise UnsafeArchiveError("Archive contains too many entries.")

        for info in infos:
            name = info.filename
            if name.endswith("/") or info.is_dir():
                continue

            suffix = Path(name).suffix.lower()
            if suffix == ".zip":
                skipped.append(name)
                continue  # nested archives are rejected, not extracted
            if suffix not in ALLOWED_ARCHIVE_MEMBER_EXTENSIONS:
                skipped.append(name)
                continue

            member_target = destination / Path(name).name  # flatten, ignore dirs
            if not _is_within_directory(destination, member_target):
                raise UnsafeArchiveError(f"Unsafe path detected in archive: {name!r}")

            if info.file_size > MAX_ZIP_MEMBER_BYTES:
                skipped.append(name)
                continue

            if info.compress_size > 0:
                ratio = info.file_size / max(info.compress_size, 1)
                if ratio > MAX_ZIP_COMPRESSION_RATIO:
                    skipped.append(name)
                    continue

            total_bytes += info.file_size
            if total_bytes > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise UnsafeArchiveError("Archive exceeds the maximum allowed extracted size.")

            with zf.open(info) as src, open(member_target, "wb") as dst:
                dst.write(src.read(MAX_ZIP_MEMBER_BYTES + 1))
            extracted.append(member_target)

    return SafeZipResult(extracted_files=extracted, skipped_files=skipped, total_bytes=total_bytes)


def sanitize_csv_cell(value: object) -> str:
    """Neutralize CSV formula-injection payloads (=, +, -, @, tab, CR)."""
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def safe_temp_dir(base: Path, name: str) -> Path:
    """Return (and create) a namespaced temp directory that stays under ``base``."""
    target = (base / name).resolve()
    if not _is_within_directory(base, target):
        raise UnsafeArchiveError("Refusing to create a temp directory outside the sandbox root.")
    target.mkdir(parents=True, exist_ok=True)
    return target


def cleanup_dir(path: Path) -> None:
    """Best-effort recursive delete of a temporary directory."""
    if not path.exists():
        return
    for child in sorted(path.rglob("*"), reverse=True):
        try:
            if child.is_file() or child.is_symlink():
                child.unlink(missing_ok=True)
            else:
                child.rmdir()
        except OSError:
            continue
    try:
        path.rmdir()
    except OSError:
        pass
