"""Resolve a download YAML against frozen metadata without touching the cache."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from ._catalog import CATALOGS, catalog

DEFAULT = Path(__file__).with_name("datasets.yaml")


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # Never let a second "ibl_bwb: all" silently replace a small selection.
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return mapping


Count = Annotated[StrictInt, Field(gt=0)]
Size = Union[Count, Literal["all"]]
Selection = Union[Size, Annotated[list[str], Field(min_length=1)]]


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: StrictInt = 42
    presets: dict[str, Size] = {}  # Anchor definitions; YAML aliases resolve them.
    datasets: Annotated[dict[str, Selection], Field(min_length=1)]


def plan(path: Optional[Path] = None):  # noqa: FA100 (Pydantic on Python 3.9)
    """Return explicit S3 files and a JSON-serializable record of the selection."""
    text = Path(path or DEFAULT).read_text()
    recipe = Recipe.model_validate(yaml.load(text, Loader=_Loader))
    files, report = [], {"seed": recipe.seed, "bytes": 0, "datasets": {}}
    for name, selection in recipe.datasets.items():
        table = catalog(name)
        entry = {}
        if isinstance(selection, list):
            ids = selection
        else:
            ids = table.ordered_ids(recipe.seed)
            if selection != "all":
                if selection > len(ids):
                    entry["note"] = f"requested {selection}, catalog has {len(ids)}"
                ids = ids[:selection]
        chosen = table.files(ids)
        files += chosen
        entry["bytes"] = sum(file.size for file in chosen)
        entry["catalog_sha256"] = hashlib.sha256(
            (CATALOGS / f"{table.name}.csv").read_bytes()
        ).hexdigest()
        entry["sessions"] = {
            sid: {
                "subject_id": table.sessions[sid].subject_id,
                "source_group": table.sessions[sid].source_group or None,
            }
            for sid in ids
        }
        report["bytes"] += entry["bytes"]
        report["datasets"][name] = entry
    return files, report
