"""Exercise the public file API against a temporary cache and simulated S3."""

import hashlib
import io
import json
import os
from dataclasses import replace
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest
from filelock import FileLock, Timeout

import nlb2.data.transfer as transfer
from nlb2.data import IntegrityError, S3File, download, verify

DATA = b"abcdef"
md5 = hashlib.md5
TAG = md5(md5(b"abc").digest() + md5(b"def").digest()).hexdigest() + "-2"
FILE = S3File("bucket", "folder/a", len(DATA), TAG, "example", part_size=3)


def response(data=DATA, offset=0, tag=TAG):
    stream = io.BytesIO(data)
    stream.status = 206 if offset else 200
    stream.headers = {"ETag": f'"{tag}"', "Content-Length": str(6 - offset)}
    if offset:
        stream.headers["Content-Range"] = f"bytes {offset}-5/6"
    return stream


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setenv("NLB2_DATA_CACHE", str(tmp_path))
    monkeypatch.setattr("nlb2.data.transfer.time.sleep", Mock())
    get = Mock()
    monkeypatch.setattr("nlb2.data.transfer.urlopen", get)
    return tmp_path / FILE.directory / FILE.key, get


def test_shared_cache_and_offline_verification(source):
    path, get = source
    other = replace(FILE, key="folder/b", etag=md5(DATA).hexdigest())
    get.side_effect = [response(), response(tag=other.etag)]
    assert download([FILE]) == [path]
    assert download([other, FILE, FILE], max_bytes=12) == [path.with_name("b"), path]
    assert verify([FILE, other]) == {
        path: {"bytes": 6, "etag": TAG},
        path.with_name("b"): {"bytes": 6, "etag": other.etag},
    }
    assert get.call_count == 2
    assert set(path.parent.iterdir()) == {path, path.with_name("b")}
    receipt = json.loads((path.parents[1] / ".nlb2/folder/a.checksums.json").read_text())
    assert receipt == {"bytes": 6, "etag": TAG, "mtime_ns": path.stat().st_mtime_ns}


def test_unchanged_cache_hits_skip_hashing(source, monkeypatch):
    path, get = source
    get.side_effect = [response()]
    download([FILE])
    check = transfer._check
    monkeypatch.setattr(transfer, "_check", Mock(side_effect=AssertionError("hashed")))
    assert download([FILE]) == [path]
    # An edit that keeps size and mtime is trusted until a full verify.
    stat = path.stat()
    path.write_bytes(b"abcxyz")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert download([FILE]) == [path]
    monkeypatch.setattr(transfer, "_check", check)
    with pytest.raises(IntegrityError, match="1 of 1 files failed"):
        verify([FILE])
    path.touch()
    with pytest.raises(IntegrityError, match="repair"):
        download([FILE])
    get.assert_called_once()


@pytest.mark.parametrize("corrupt", [b"abc", b"abcxyz"], ids=["truncated", "same-size"])
def test_corruption_with_preserved_mtime(source, corrupt):
    path, get = source
    get.side_effect = [response(), response()]
    download([FILE])
    stat = path.stat()
    path.write_bytes(corrupt)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    if len(corrupt) != FILE.size:
        with pytest.raises(IntegrityError, match="wrong size"):
            download([FILE])
    with pytest.raises(IntegrityError):
        verify([FILE])
    assert download([FILE], repair=True) == [path]
    assert path.read_bytes() == DATA
    assert get.call_count == 2


def test_stale_receipt_triggers_full_check(source):
    path, get = source
    get.side_effect = [response()]
    download([FILE])
    receipt = path.parents[1] / ".nlb2/folder/a.checksums.json"
    receipt.write_text('{"md5": "old format"}')
    assert download([FILE]) == [path]
    assert json.loads(receipt.read_text())["etag"] == TAG
    get.assert_called_once()


def test_preflight(source, tmp_path):
    _, get = source
    with pytest.raises(ValueError, match="max_bytes"):
        download([FILE], max_bytes=5)
    with pytest.raises(ValueError, match="Conflicting"):
        download([FILE, replace(FILE, bucket="other")])
    with pytest.raises(IntegrityError):
        verify([FILE], cache=tmp_path / "missing")
    assert not list(tmp_path.iterdir())
    get.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [{"bucket": "a.b"}, {"size": 0}, {"etag": "bad"}, {"part_size": 0}, {"part_size": 2}],
)
def test_invalid_descriptor(changes):
    with pytest.raises(ValueError, match="Invalid S3 file"):
        replace(FILE, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"key": "/abs"},
        {"key": "../a"},
        {"key": r"a\b"},
        {"key": "C:/a"},
        {"key": ".NLB2/a"},
        {"directory": ".."},
        {"directory": "a/b"},
        {"key": "folder/a/b"},
        {"key": "folder/a.lock/b"},
        {"key": "other", "path": "../a"},
        {"key": "other", "path": "folder/a/b"},
    ],
)
def test_conflicts_rejected_before_io(source, tmp_path, changes):
    _, get = source
    files = [FILE, replace(FILE, **changes)]
    for operation in (download, verify):
        with pytest.raises(ValueError):
            operation(files)
    assert not list(tmp_path.iterdir())
    get.assert_not_called()


@pytest.mark.parametrize("link", ["folder", ".nlb2", ".nlb2/folder/a.lock"])
def test_redirected_cache_path(source, tmp_path, link):
    path, get = source
    target = path.parents[1] / link
    target.parent.mkdir(parents=True)
    target.symlink_to(
        tmp_path / "outside", target_is_directory=not link.endswith(".lock")
    )
    with pytest.raises(ValueError, match="Redirected"):
        download([FILE])
    get.assert_not_called()


def test_path_names_cached_file_and_key_names_source(source):
    path, get = source
    named = replace(FILE, key="blobs/123", path="000140/sub-x/a.nwb")
    get.side_effect = [response()]
    target = path.parents[1] / "000140/sub-x/a.nwb"
    assert download([named]) == [target]
    assert get.call_args[0][0].full_url.endswith("/blobs/123")
    assert (path.parents[1] / ".nlb2/000140/sub-x/a.nwb.checksums.json").is_file()
    assert list(verify([named])) == [target]


def test_metadata_suffixes_are_valid_recording_names(source):
    path, get = source
    files = [
        replace(FILE, key=FILE.key + ext)
        for ext in (".lock", ".part", ".checksums.json", ".checksums.json.tmp")
    ]
    get.side_effect = [response() for _ in files]
    assert download(files) == list(verify(files))
    assert len(list(path.parent.iterdir())) == len(files)


def test_existing_file_reused_without_moving_old_metadata(source):
    path, get = source
    path.parent.mkdir(parents=True)
    path.write_bytes(DATA)
    old = path.with_name("a.checksums.json")
    old.write_bytes(b"untouched")
    assert download([FILE]) == [path]
    assert old.read_bytes() == b"untouched"
    receipt = json.loads((path.parents[1] / ".nlb2/folder/a.checksums.json").read_text())
    assert set(receipt) == {"bytes", "etag", "mtime_ns"}
    get.assert_not_called()


def test_interruption_and_resume(source):
    path, get = source
    interrupted = response()
    interrupted.read = Mock(side_effect=[b"abc", KeyboardInterrupt])
    get.side_effect = [interrupted, response(b"def", 3)]
    with pytest.raises(KeyboardInterrupt):
        download([FILE])
    assert not path.exists()
    assert download([FILE]) == [path]
    assert get.call_args.args[0].get_header("Range") == "bytes=3-"
    assert get.call_args.args[0].get_header("If-match") == f'"{TAG}"'
    assert path.read_bytes() == DATA


@pytest.mark.parametrize("fault", ["status", "ETag", "Content-Range", "Content-Length"])
def test_reject_invalid_resume(source, fault):
    path, get = source
    bad = response(b"def", 3)
    if fault == "status":
        bad.status = 200
    else:
        bad.headers[fault] = "invalid"
    get.side_effect = [response(b"abc"), bad]
    with pytest.raises(IntegrityError, match="range"):
        download([FILE])
    assert not path.exists()
    partial = path.parents[1] / f".nlb2/folder/a.{TAG}.part"
    assert partial.read_bytes() == b"abc"


def test_corrupt_prefix_restarts_from_zero(source):
    path, get = source
    get.side_effect = [response(b"xxx"), response(b"def", 3), response()]
    with pytest.raises(OSError):
        download([FILE], retries=0)
    assert download([FILE]) == [path]
    assert get.call_args.args[0].get_header("Range") is None


def test_repair_keeps_old_file_until_verified(source):
    path, get = source
    path.parent.mkdir(parents=True)
    path.write_bytes(b"broken")
    with pytest.raises(IntegrityError, match="repair"):
        download([FILE])
    get.assert_not_called()
    get.side_effect = [response(b"badbad"), response()]
    with pytest.raises(IntegrityError):
        download([FILE], repair=True)
    assert path.read_bytes() == b"broken"
    download([FILE], repair=True)
    assert path.read_bytes() == DATA


@pytest.mark.parametrize("code,attempts", [(412, 1), (429, 3), (503, 3)])
def test_retry_budget(source, code, attempts):
    _, get = source
    get.side_effect = HTTPError("url", code, "error", {}, None)
    with pytest.raises(OSError):
        download([FILE], retries=2)
    assert get.call_count == attempts


def test_concurrent_writer(source):
    path, get = source
    lock = path.parents[1] / ".nlb2/folder/a.lock"
    lock.parent.mkdir(parents=True)
    with FileLock(str(lock)), pytest.raises(Timeout):
        download([FILE])
    get.assert_not_called()
