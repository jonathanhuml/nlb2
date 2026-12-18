"""Offline coverage of YAML selection and the download command."""

import json
from unittest.mock import Mock

import pytest
import yaml

from nlb2.cli import main
from nlb2.data import IntegrityError, catalog
from nlb2.data._catalog import Catalog
from nlb2.data.recipe import DEFAULT, plan

PRESETS = DEFAULT.read_text().split("\ndatasets:")[0]


def run(*args):
    return main(["data", "download", *args])


def write(tmp_path, body):
    path = tmp_path / "config.yaml"
    path.write_text(body)
    return path


def test_default_takes_one_session_per_dataset():
    files, report = plan()
    assert list(report["datasets"]) == [
        "allen_vcn",
        "ibl_bwb",
        "nlb",
        "falcon_h1",
        "falcon_h2",
        "falcon_m1",
        "falcon_m2",
        "falcon_b1",
    ]
    assert all(len(d["sessions"]) == 1 for d in report["datasets"].values())
    assert report["bytes"] == sum(f.size for f in files)


@pytest.mark.parametrize("dataset,total", [("allen_vcn", 58), ("ibl_bwb", 452)])
def test_preset_aliases_nest(tmp_path, dataset, total):
    previous = []
    for value, size in [("*tiny", 1), ("*small", 10), ("all", total)]:
        path = write(tmp_path, f"{PRESETS}\ndatasets:\n  {dataset}: {value}\n")
        files, report = plan(path)
        sessions = report["datasets"][dataset]["sessions"]
        ids = list(sessions)
        assert len(files) == len(ids) == size
        assert ids[: len(previous)] == previous
        if value == "*small":
            assert len({s["subject_id"] for s in sessions.values()}) == size
        previous = ids


def test_counts_cap_at_catalog_size(tmp_path, monkeypatch):
    full = catalog("allen_vcn")
    ids = full.ordered_ids(42)[:3]
    small = Catalog(full.name, {sid: full.sessions[sid] for sid in ids})
    monkeypatch.setattr("nlb2.data.recipe.catalog", lambda name: small)
    entry = plan(write(tmp_path, "datasets: {allen_vcn: 10}"))[1]["datasets"]["allen_vcn"]
    assert list(entry["sessions"]) == ids
    assert entry["note"] == "requested 10, catalog has 3"


def test_cli(tmp_path, monkeypatch, capsys):
    get = Mock(return_value=[tmp_path / "file"])
    monkeypatch.setattr("nlb2.cli.download", get)
    assert run("--dry-run") == 0
    assert json.loads(capsys.readouterr().out)["bytes"] == plan()[1]["bytes"]
    get.assert_not_called()
    path = write(tmp_path, "datasets: {ibl_bwb: 1}")
    assert run("-c", str(path), "--cache", str(tmp_path), "--repair") == 0
    get.assert_called_once_with(plan(path)[0], cache=tmp_path, repair=True)


def test_verify_command(tmp_path, monkeypatch, capsys):
    path = write(tmp_path, "datasets: {ibl_bwb: 1}")
    check = Mock(return_value={tmp_path / "a": {"bytes": 2_000_000_000, "etag": "x"}})
    monkeypatch.setattr("nlb2.cli.verify", check)
    assert main(["data", "verify", "-c", str(path), "--cache", str(tmp_path)]) == 0
    assert "Verified 1 files (2.00 GB)" in capsys.readouterr().out
    check.assert_called_once_with(plan(path)[0], cache=tmp_path)
    check.side_effect = IntegrityError("1 of 1 files failed")
    assert main(["data", "verify", "-c", str(path)]) == 2
    assert "1 of 1 files failed" in capsys.readouterr().err


def test_explicit_sessions_keep_request_order(tmp_path):
    ids = ["757216464", "715093703"]
    path = write(tmp_path, yaml.safe_dump({"datasets": {"allen_vcn": ids}}))
    files, report = plan(path)
    assert files == catalog("allen_vcn").files(ids)
    assert list(report["datasets"]["allen_vcn"]["sessions"]) == ids


def test_custom_count_and_seed_ignore_cache(tmp_path, monkeypatch):
    path = write(tmp_path, "seed: 0\ndatasets: {ibl_bwb: 5}")
    cache = tmp_path / "cache"
    monkeypatch.setenv("NLB2_DATA_CACHE", str(cache))
    files, report = plan(path)
    assert not cache.exists()
    ids = list(report["datasets"]["ibl_bwb"]["sessions"])
    assert ids == catalog("ibl_bwb").ordered_ids(0)[:5]
    for f in files:
        target = cache / f.directory / f.key
        target.parent.mkdir(exist_ok=True, parents=True)
        target.touch()
        assert plan(path) == (files, report)


@pytest.mark.parametrize(
    "body",
    [
        "seed: 1",
        "datasets: {}",
        "datasets: {allen_vcn: 1, allen_vcn: 2}",
        "download: {dataset: allen_vcn, sessions: 1}",
        "datasets: {allen_vcn: 1}\nmax_bytes: 4000000000",
        "datasets: {allen_vcn: tiny}",
        "datasets: {allen_vcn: *tiny}",
        "datasets: {allen_vcn: [unknown]}",
        "datasets: {allen_vcn: {train: 1}}",
        "datasets: {unknown: 1}",
        "datasets: {ibl_bwb: []}",
        "datasets: {ibl_bwb: true}",
        "datasets: {ibl_bwb: 0}",
        "seed: false\ndatasets: {ibl_bwb: 1}",
        "presets: {tiny: &tiny 0}\ndatasets: {ibl_bwb: *tiny}",
    ],
)
def test_invalid_yaml_before_download(tmp_path, monkeypatch, body):
    get = Mock()
    monkeypatch.setattr("nlb2.cli.download", get)
    assert run("-c", str(write(tmp_path, body))) == 2
    get.assert_not_called()
