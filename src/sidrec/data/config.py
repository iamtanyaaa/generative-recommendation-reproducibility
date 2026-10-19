"""Versioned dataset recipes; transfer credentials do not belong here."""

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

from sidrec.paths import ROOT


@dataclass(frozen=True)
class Source:
    path: str
    format: str
    role: str = "interactions"
    url: str = ""
    sha256: str = ""
    id_field: str = ""

    def __post_init__(self):
        p = PurePosixPath(self.path)
        if not self.path or p.is_absolute() or ".." in p.parts or "\\" in self.path:
            raise ValueError("Source path must be a relative file")
        if self.format not in {"jsonl", "python_literal", "csv", "parquet"}:
            raise ValueError("Unknown source format")
        if self.role not in {"interactions", "train", "validation", "test", "metadata"}:
            raise ValueError("Unknown source role")
        if self.format == "python_literal" and self.role != "metadata":
            raise ValueError("Python literal format is only supported for metadata")
        if self.sha256 and (
            len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256)
        ):
            raise ValueError("Invalid SHA256")
        if self.url and not self.url.startswith("https://"):
            raise ValueError("Official downloads require HTTPS")


@dataclass(frozen=True)
class Recipe:
    name: str
    protocol: str
    timestamp_unit: str
    user_field: str
    item_field: str
    time_field: str
    sources: list[Source]
    timestamp_origin: str = "unix"
    interaction: str = "all_reviews"
    deduplication: str = "keep"
    k_core: int = 0
    core_degree: str = "unique_neighbors"
    cold_users: str = "drop"
    cold_items: str = "keep"
    original_users: bool = False
    reference: list[str] = field(default_factory=list)
    source_revision: str = ""
    split_code_revision: str = ""
    expected_input_events: int = 0

    def __post_init__(self):
        if self.protocol not in {"global_event_70_15_15", "yambda_official", "author_splits"}:
            raise ValueError("Unknown splitting protocol")
        if self.timestamp_unit not in {"s", "ms"} or self.timestamp_origin not in {
            "unix",
            "relative",
        }:
            raise ValueError("Invalid timestamp semantics")
        if self.interaction not in {"all_reviews", "listen_plus"}:
            raise ValueError("Invalid interaction rule")
        if self.deduplication not in {"keep", "latest"} or self.core_degree not in {
            "events",
            "unique_neighbors",
        }:
            raise ValueError("Invalid filtering rule")
        if type(self.k_core) is not int or self.k_core < 0:
            raise ValueError("Invalid core threshold")
        if self.cold_users not in {"drop", "preserve_author"} or self.cold_items != "keep":
            raise ValueError("Invalid cold policy")
        if not self.sources or len({s.path for s in self.sources}) != len(self.sources):
            raise ValueError("Sources must have distinct paths")
        roles = [s.role for s in self.sources if s.role != "metadata"]
        if sum(s.role == "metadata" for s in self.sources) > 1:
            raise ValueError("Expected at most one full item metadata source")
        expected = (
            ["train", "validation", "test"]
            if self.protocol == "author_splits"
            else ["interactions"]
        )
        if sorted(roles) != sorted(expected):
            raise ValueError("Source roles disagree with protocol")
        if self.protocol == "author_splits" and (self.k_core or self.deduplication != "keep"):
            raise ValueError("Author splits must not be re-filtered or deduplicated")

    def snapshot(self):
        return asdict(self)


DATASETS = ("yambda-50m", "amazon-2023-video-games", "amazon-2014-beauty", "yelp")


def load_recipe(name_or_path, configs=None):
    """Load a named checkout recipe or an explicitly supplied TOML path."""
    path = Path(name_or_path)
    if path.suffix != ".toml":
        if configs is None:
            configs = ROOT / "configs/datasets"
        path = Path(configs) / f"{name_or_path}.toml"
    return recipe_from_dict(tomllib.loads(path.read_text()))


def recipe_from_dict(values):
    values = dict(values)
    values["sources"] = [Source(**s) for s in values["sources"]]
    return Recipe(**values)
