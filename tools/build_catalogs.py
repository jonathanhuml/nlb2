"""Refresh public recording metadata for review. No recordings are downloaded."""

import argparse
import csv
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

BWB = (
    "https://raw.githubusercontent.com/brainbench-org/ibl-bwb/"
    "a60f41fbeb192dc17690fa475884bb4b40790d86/ibl_brain_wide_bench_2026/data/"
)
BWM = (
    "https://raw.githubusercontent.com/int-brain-lab/paper-brain-wide-map/"
    "118fc36cb3602934466ad2c6087c2b3b441f9f1f/brainwidemap/fixtures/2023_12_bwm_release.csv"
)
ALLEN = "visual-coding-neuropixels/ecephys-cache/"
IBL = "brainsets/selected_units/ibl_brain_wide_bench_2026/"
S3_PART = 8 * 1024 * 1024
DANDI = "https://api.dandiarchive.org/api"
DANDI_PART = 64 * 1024 * 1024  # dandi-cli upload part size
NLB = {
    "area2_bump": "000127",
    "mc_maze": "000128",
    "mc_rtt": "000129",
    "dmfc_rsg": "000130",
    "mc_maze_large": "000138",
    "mc_maze_medium": "000139",
    "mc_maze_small": "000140",
}
FALCON = {
    "falcon_h1": ["000954"],
    "falcon_h2": ["000950"],
    "falcon_m1": ["000941", "001209"],
    "falcon_m2": ["000953"],
    "falcon_b1": ["001046"],
}


def read(url):
    with urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def inventory(bucket, prefix):
    xml = ET.fromstring(
        read(f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}")
    )
    if xml.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete S3 listing. Check pagination before updating.")
    return {
        obj.findtext("{*}Key"): (
            obj.findtext("{*}Size"),
            obj.findtext("{*}ETag").strip('"'),
        )
        for obj in xml.findall("{*}Contents")
    }


def allen():
    bucket = "allen-brain-observatory"
    objects = inventory(bucket, ALLEN)
    table = read(f"https://{bucket}.s3.amazonaws.com/{ALLEN}sessions.csv")
    for row in csv.DictReader(table.splitlines()):
        if row["has_nwb"] == "True":
            sid = row["id"]
            key = f"{ALLEN}session_{sid}/session_{sid}.nwb"
            yield (
                sid,
                row["specimen_id"],
                row["date_of_acquisition"][:10],
                row["session_type"],
                "",
                "Allen_VCN",
                bucket,
                key,
                *objects[key],
                "",
                S3_PART,
            )


def ibl():
    bucket = "brain-wide-bench"
    objects = inventory(bucket, IBL)
    sessions = {}
    for row in csv.DictReader(read(BWM).splitlines()):
        identity = row["subject"], row["date"]
        if sessions.setdefault(row["eid"], identity) != identity:
            raise ValueError(f"Conflicting metadata for {row['eid']}")
    for group in ("pretrain", "eval"):
        for sid in read(BWB + group + "_eids.txt").split():
            key = f"{IBL}{group}/{sid}.h5"
            yield (
                sid,
                *sessions[sid],
                "",
                group,
                "IBL_BWB",
                bucket,
                key,
                *objects[key],
                "",
                S3_PART,
            )


def dandi_assets(dandiset):
    """Yield asset metadata from the latest published version, else the draft."""
    versions = json.loads(read(f"{DANDI}/dandisets/{dandiset}/versions/"))["results"]
    version = max(
        (v["version"] for v in versions if v["version"] != "draft"), default="draft"
    )
    url = f"{DANDI}/dandisets/{dandiset}/versions/{version}/assets/?page_size=1000"
    while url:
        page = json.loads(read(url))
        for asset in page["results"]:
            yield json.loads(read(f"{DANDI}/assets/{asset['asset_id']}/"))
        url = page["next"]


def dandi_file(dandiset, meta, directory):
    """Locate the asset's S3 blob and confirm S3 serves the DANDI etag."""
    blob = next(u for u in meta["contentUrl"] if ".s3.amazonaws.com/" in u)
    bucket, key = re.fullmatch(r"https://([a-z0-9-]+)\.s3\.amazonaws\.com/(.+)", blob).groups()
    size, etag = meta["contentSize"], meta["digest"]["dandi:dandi-etag"]
    with urlopen(Request(blob, method="HEAD"), timeout=60) as response:
        served = response.headers["ETag"].strip('"'), int(response.headers["Content-Length"])
    parts = int(etag.rpartition("-")[2])
    if served != (etag, size) or parts != math.ceil(size / DANDI_PART):
        raise ValueError(f"Unexpected S3 object for {meta['path']}")
    return directory, bucket, key, size, etag, f"{dandiset}/{meta['path']}", DANDI_PART


def recorded_on(meta):
    return next(
        g["startDate"][:10]
        for g in meta["wasGeneratedBy"]
        if g.get("schemaKey") == "Session"
    )


def sessions_to_rows(sessions):
    """Repeat each session's metadata on its file rows, dated by its earliest file."""
    for sid, (subject, group, files) in sessions.items():
        day = min(d for d, _ in files)
        for _, file in files:
            yield (sid, subject, day, "", group, *file)


def nlb():
    sessions = {}
    for name, dandiset in NLB.items():
        files = []
        for meta in dandi_assets(dandiset):
            subject = re.fullmatch(r"sub-([^/]+)/.+\.nwb", meta["path"])[1]
            files.append((recorded_on(meta), dandi_file(dandiset, meta, "NLB")))
        sessions[name] = subject, "", files
    return sessions_to_rows(sessions)


def falcon(dandisets):
    sessions = defaultdict(lambda: [None, None, []])
    pattern = r"sub-(.+)-held-(in|out)-(?:calib|minival)/[^/]+_ses-([^_/]+)(?:_[^/]*)?\.nwb"
    for dandiset in dandisets:
        for meta in dandi_assets(dandiset):
            subject, group, ses = re.fullmatch(pattern, meta["path"]).groups()
            session = sessions[f"{subject}_{ses}"]
            if session[0] not in (None, subject) or session[1] not in (None, f"held-{group}"):
                raise ValueError(f"Conflicting metadata for {meta['path']}")
            session[0], session[1] = subject, f"held-{group}"
            session[2].append((recorded_on(meta), dandi_file(dandiset, meta, "FALCON")))
    return sessions_to_rows(sessions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for candidate CSVs")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    builders = {
        "allen_vcn": allen,
        "ibl_bwb": ibl,
        "nlb": nlb,
        **{name: (lambda d=d: falcon(d)) for name, d in FALCON.items()},
    }
    for name, build in builders.items():
        rows = sorted(build(), key=lambda r: (r[0], r[10] or r[7]))
        if not rows or len({(r[5], r[10] or r[7]) for r in rows}) != len(rows):
            raise ValueError(f"Empty or duplicate file list for {name}")
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                [
                    "session_id",
                    "subject_id",
                    "recorded_on",
                    "protocol",
                    "source_group",
                    "directory",
                    "bucket",
                    "key",
                    "size",
                    "etag",
                    "path",
                    "part_size",
                ]
            )
            writer.writerows(rows)


if __name__ == "__main__":
    main()
