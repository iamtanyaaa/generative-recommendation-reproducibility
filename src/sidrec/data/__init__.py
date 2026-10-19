"""Data formats, native preparation profiles and validated Parquet event artifacts."""

from importlib import import_module
from typing import Any

from .config import DATASETS, Recipe, Source, load_recipe

__all__ = [
    "DATASETS",
    "Recipe",
    "Source",
    "load_recipe",
    "load_artifact",
    "run_pipeline",
    "validate_artifact",
]


def __getattr__(name: str) -> Any:
    """Load Parquet processing only when its public API is requested."""
    if name not in {"load_artifact", "run_pipeline", "validate_artifact"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(".artifacts", __name__), name)
    globals()[name] = value
    return value
