# Recording selection

`nlb2 data download` reads [datasets.yaml](../../src/nlb2/data/datasets.yaml), which takes one session from every dataset. Add `--dry-run` to print the sessions, subjects and bytes without downloading.

```yaml
seed: 42

presets:
  tiny: &tiny 1
  small: &small 10

datasets:
  allen_vcn: *tiny
  ibl_bwb: *tiny
  nlb: *tiny
  falcon_h1: *tiny
  falcon_h2: *tiny
  falcon_m1: *tiny
  falcon_m2: *tiny
  falcon_b1: *tiny
```

To customize, copy the file, edit `datasets`, and pass it with `-c my.yaml`. Each value is a preset alias, a count such as `5`, `all`, or session IDs in order, e.g. `["757216464", "771160300"]`. Delete a line to skip that dataset. Anchors only work within one file, so a custom file defines its own presets or uses plain counts.

| Dataset | Source | tiny | small | all |
|---|---|---|---|---|
| `allen_vcn` | Allen S3 | 1 session, 2.86 GB | 10 sessions, 26.76 GB | 58 sessions, 145 GB |
| `ibl_bwb` | BrainWideBench S3 | 1 session, 236 MB | 10 sessions, 3.09 GB | 452 sessions, 142 GB |
| `nlb` | DANDI | 1 dataset, 1.82 GB | all 7, 2.84 GB | 7 datasets, 2.84 GB |
| `falcon_h1` | DANDI | 8 MB | 40 MB | 27 sessions, 102 MB |
| `falcon_h2` | DANDI | 39 MB | 450 MB | 26 sessions, 1.22 GB |
| `falcon_m1` | DANDI | 60 MB | 360 MB | 15 sessions, 545 MB |
| `falcon_m2` | DANDI | 329 MB | 11.07 GB | 13 sessions, 15.92 GB |
| `falcon_b1` | DANDI | 266 MB | all 6, 1.29 GB | 6 sessions, 1.29 GB |

Files are saved exactly as published: BrainWideBench as torch_brain HDF5, the rest as NWB. Allen's separate LFP files are not in the catalog. FALCON M2 files also contain a continuous `ElectricalSeries`, so M2 is larger than its spikes alone.

NLB sessions are the seven benchmark datasets (`mc_maze`, `mc_rtt`, `area2_bump`, `dmfc_rsg`, `mc_maze_large`, `mc_maze_medium`, `mc_maze_small`), each with its train and test NWB. They are cached as `<cache>/NLB/<dandiset>/sub-*/...nwb`, so `nlb2 prepare-nlb --search-root <cache>/NLB` finds them. FALCON sessions are named `<subject>_<session>`. Held-in sessions include calibration and minival files, held-out sessions calibration only, and `source_group` records which.

The seed orders subjects and each subject's sessions, and selection takes one session per subject per round. With the same seed and catalog, `tiny` is a prefix of `small` and both are prefixes of `all`, regardless of local cache contents. A count larger than a catalog returns the whole catalog and adds a `note` to the report. Reruns skip files whose size and modification time are unchanged since their last full checksum, so they return in seconds. `nlb2 data verify -c my.yaml` re-hashes every selected file, and `--repair` replaces corrupted ones. To clear a dataset, delete its folder under the cache. BWB's published `pretrain` and `eval` labels remain available as `source_group` metadata. Selection assigns no train, validation or test roles.

```python
from nlb2.data import catalog, download

table = catalog("allen_vcn")
ids = table.ordered_ids(seed=42)[:5]
paths = download(table.files(ids))
```

To review an inventory refresh, run `python tools/build_catalogs.py /tmp/candidates` and compare the output to [the packaged CSVs](../../src/nlb2/data/catalogs). This reads only public metadata. Save the dry-run JSON to record the catalog digests, seed and selected IDs.
