"""Check the released recording inventory without downloading any data."""

from collections import Counter
from dataclasses import replace

import pytest

from nlb2.data import catalog
from nlb2.data.transfer import _paths


CATALOGS = [
    ("allen_vcn", 58, 58, 144965967784),
    ("ibl_bwb", 452, 452, 141860656706),
    ("nlb", 7, 14, 2840603173),
    ("falcon_h1", 27, 40, 102258934),
    ("falcon_h2", 26, 47, 1224956736),
    ("falcon_m1", 15, 23, 545346637),
    ("falcon_m2", 13, 20, 15916372200),
    ("falcon_b1", 6, 9, 1286915940),
]


@pytest.mark.parametrize("name,sessions,count,size", CATALOGS)
def test_catalog(name, sessions, count, size, tmp_path):
    table = catalog(name)
    files = table.files(table.sessions)
    assert len(table.sessions) == sessions
    assert len(files) == len(_paths(files, tmp_path)) == count
    assert len({(f.path or f.key).casefold() for f in files}) == count
    assert sum(f.size for f in files) == size
    assert not list(tmp_path.iterdir())


def test_multi_file_sessions():
    nlb = catalog("nlb")
    files = nlb.files(["mc_maze_small"])
    assert [f.path.rsplit("_", 2)[1] for f in files] == ["desc-test", "desc-train"]
    assert {f.part_size for f in files} == {64 * 1024 * 1024}
    m1 = catalog("falcon_m1")
    assert {s.subject_id for s in m1.sessions.values()} == {"MonkeyL", "MonkeyX"}
    assert Counter(s.source_group for s in m1.sessions.values()) == {
        "held-in": 8,
        "held-out": 7,
    }


def test_session_lookup():
    table = catalog("allen_vcn")
    ids = ["757216464", "715093703"]
    assert table.sessions[ids[0]].subject_id == "733457989"
    assert table.sessions[ids[0]].protocol == "brain_observatory_1.1"
    assert table.files(ids) == [f for sid in ids for f in table.sessions[sid].files]
    with pytest.raises(ValueError, match="Unknown catalog"):
        catalog("../allen_vcn")
    with pytest.raises(TypeError):
        table.files(ids[0])
    for invalid in (ids * 2, ["missing"]):
        with pytest.raises(ValueError):
            table.files(invalid)


@pytest.mark.parametrize("name", [c[0] for c in CATALOGS])
def test_round_robin(name):
    table = catalog(name)
    ids = table.ordered_ids(42)
    reversed_table = replace(table, sessions=dict(reversed(table.sessions.items())))
    assert ids == reversed_table.ordered_ids(42)
    assert ids != table.ordered_ids(0)
    assert len(ids) == len(table.sessions) and set(ids) == set(table.sessions)

    remaining = Counter(row.subject_id for row in table.sessions.values())
    subjects = [table.sessions[sid].subject_id for sid in ids]
    order = list(dict.fromkeys(subjects))
    while order:
        assert subjects[: len(order)] == order
        subjects = subjects[len(order) :]
        remaining.subtract(order)
        order = [s for s in order if remaining[s]]
    assert not subjects


def test_bwb_preserves_published_metadata():
    table = catalog("ibl_bwb")
    assert Counter(row.source_group for row in table.sessions.values()) == {
        "pretrain": 423,
        "eval": 29,
    }
