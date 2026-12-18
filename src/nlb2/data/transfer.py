"""Verified, resumable downloads for public S3 objects with MD5-based ETags."""

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from http.client import IncompleteRead
from pathlib import Path
from typing import NamedTuple, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from filelock import FileLock

PART_SIZE = 8 * 1024 * 1024  # Default multipart size (Allen VCN, IBL BWB). DANDI uses 64 MiB.
TRANSIENT = {408, 429, 500, 502, 503, 504}


class IntegrityError(ValueError):
    """The source or cached file differs from the expected metadata."""


@dataclass(frozen=True)
class S3File:
    """One public object, stored under <cache>/<directory>/<path>, where path defaults to key."""

    bucket: str
    key: str
    size: int
    etag: str
    directory: str
    path: Optional[str] = None  # noqa: FA100 (Python 3.9)
    part_size: int = PART_SIZE  # Upload part size behind a multipart ETag.

    def __post_init__(self):
        match = re.fullmatch(r"[0-9a-f]{32}(?:-([1-9][0-9]*))?", self.etag)
        valid = (
            self.size > 0
            and self.part_size > 0
            and re.fullmatch(r"[a-z0-9][a-z0-9-]*", self.bucket)
            and match
            and (not match[1] or int(match[1]) == math.ceil(self.size / self.part_size))
        )
        if not valid:
            raise ValueError(f"Invalid S3 file: {self}")


class _Metadata(NamedTuple):
    lock: Path
    partial: Path
    receipt: Path
    temp: Path


def _paths(files, cache):
    """Check the whole request before creating directories or opening files."""
    root = Path(
        cache or os.environ.get("NLB2_DATA_CACHE") or "~/.cache/nlb2"
    ).expanduser()
    resolved = root.resolve()
    paths = {}
    targets = set()
    for file in files:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", file.directory):
            raise ValueError("Expected a single cache directory name")
        relative = file.path or file.key
        parts = relative.split("/")
        if parts[0].casefold() == ".nlb2" or any(
            part in ("", ".", "..") or "\\" in part or ":" in part for part in parts
        ):
            raise ValueError(f"Invalid cache path: {relative}")

        dataset = root / file.directory
        path = dataset / relative
        if path in paths and paths[path][0] == file:
            continue
        base = dataset / ".nlb2" / relative
        meta = _Metadata(
            base.with_name(f"{base.name}.lock"),
            base.with_name(f"{base.name}.{file.etag}.part"),
            base.with_name(f"{base.name}.checksums.json"),
            base.with_name(f"{base.name}.checksums.json.tmp"),
        )
        for target in (path, *meta):
            # Permit a symlink for the cache root, but no redirects beneath it.
            if target.resolve() != resolved / target.relative_to(root):
                raise ValueError(f"Redirected cache path: {target}")
            if target in targets or target.is_dir():
                raise ValueError(f"Conflicting files for {target}")
            targets.add(target)
        paths[path] = file, meta

    parents = {p for target in targets for p in target.parents}
    if targets & parents or any(p.is_file() for p in parents):
        raise ValueError("Conflicting file and directory paths")
    return paths


def _check(path, file):
    """Recompute the S3 ETag in one sequential pass."""
    if not path.is_file() or path.stat().st_size != file.size:
        raise IntegrityError(f"Missing file or wrong size: {path}")
    multipart = "-" in file.etag
    digest = hashlib.md5()
    count = 0
    with path.open("rb") as stream:
        while block := stream.read(file.part_size):
            digest.update(hashlib.md5(block).digest() if multipart else block)
            count += 1
    tag = f"{digest.hexdigest()}-{count}" if multipart else digest.hexdigest()
    if tag != file.etag:
        raise IntegrityError(f"Checksum mismatch: {path}")
    return {"bytes": file.size, "etag": tag}


def _unchanged(path, file, receipt):
    """True if size and mtime match the receipt written after the last full check."""
    try:
        saved = json.loads(receipt.read_bytes())
        stat = path.stat()
    except (OSError, ValueError):
        return False
    return stat.st_size == file.size and saved == {
        "bytes": file.size, "etag": file.etag, "mtime_ns": stat.st_mtime_ns
    }


def verify(files: Iterable[S3File], *, cache=None) -> dict:
    """Re-hash every cached file offline. Raise listing all missing or corrupt files."""
    checked, failed = {}, []
    for path, (file, _) in _paths(files, cache).items():
        try:
            checked[path] = _check(path, file)
        except IntegrityError as exc:
            failed.append(str(exc))
    if failed:
        total = len(checked) + len(failed)
        raise IntegrityError(f"{len(failed)} of {total} files failed:\n" + "\n".join(failed))
    return checked


def _request(file, partial, offset):
    url = f"https://{file.bucket}.s3.amazonaws.com/{quote(file.key)}"
    headers = {"If-Match": f'"{file.etag}"'}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if (
            response.status != (206 if offset else 200)
            or response.headers.get("ETag") != headers["If-Match"]
            or response.headers.get("Content-Length") != str(file.size - offset)
            or (
                offset
                and response.headers.get("Content-Range")
                != f"bytes {offset}-{file.size - 1}/{file.size}"
            )
        ):
            raise IntegrityError(f"Source or range mismatch: {file.key}")
        with partial.open("ab" if offset else "wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
    if partial.stat().st_size != file.size:
        raise IncompleteRead(b"", file.size - partial.stat().st_size)


def _transfer(file, partial, retries):
    for attempt in range(retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == file.size:
            return
        try:
            _request(file, partial, offset)
            return
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code not in TRANSIENT:
                raise
            if attempt == retries:
                raise OSError(f"Rerun to resume {partial}: {exc}") from exc
            time.sleep(min(2**attempt, 8))


def _ensure(path, file, meta, retries, repair):
    if path.exists():
        if not repair and _unchanged(path, file, meta.receipt):
            return
        try:
            hashes = _check(path, file)
        except IntegrityError as exc:
            if not repair:
                raise IntegrityError(f"{exc}. Use repair=True to replace it.") from exc
        else:
            _save(meta, path, hashes)
            return

    partial = meta.partial
    if partial.exists() and partial.stat().st_size > file.size:
        partial.unlink()
    resumed = partial.exists() and partial.stat().st_size > 0
    while True:
        _transfer(file, partial, retries)
        try:
            hashes = _check(partial, file)
            break
        except IntegrityError:
            partial.unlink()
            if not resumed:
                raise
            resumed = False  # Retry a corrupt prefix once from scratch.
    partial.replace(path)
    _save(meta, path, hashes)


def _save(meta, path, hashes):
    receipt = {**hashes, "mtime_ns": path.stat().st_mtime_ns}
    meta.temp.write_text(json.dumps(receipt, sort_keys=True) + "\n")
    meta.temp.replace(meta.receipt)


def download(
    files: Iterable[S3File], *, cache=None, max_bytes=None, retries=3, repair=False
) -> list[Path]:
    """Return unique paths in request order. The size cap includes cache hits.

    Cache hits whose size and mtime are unchanged since their last full check are
    reused without hashing unless repair=True; verify() re-hashes everything.
    """
    paths = _paths(files, cache)
    if retries < 0:
        raise ValueError("Retries must be nonnegative")
    if max_bytes is not None and sum(f.size for f, _ in paths.values()) > max_bytes:
        raise ValueError("Requested files exceed max_bytes")
    for path, (file, meta) in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        meta.lock.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(meta.lock), timeout=0):
            _ensure(path, file, meta, retries, repair)
    return list(paths)
