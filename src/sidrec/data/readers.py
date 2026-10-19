"""Strict local source readers; no implicit network or rating threshold."""

import gzip
import json
from datetime import datetime, timezone

import polars as pl


def read_events(path, source, recipe):
    if source.format == "parquet":
        frame = pl.read_parquet(path)
    elif source.format == "csv":
        frame = pl.read_csv(
            path,
            schema_overrides={
                recipe.user_field: pl.String,
                recipe.item_field: pl.String,
                recipe.time_field: pl.Int64,
            },
            columns=[recipe.user_field, recipe.item_field, recipe.time_field],
        )
    else:
        rows = []
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line, raw in enumerate(handle, 1):
                row = json.loads(raw)
                try:
                    user, item, ts = (
                        row[recipe.user_field],
                        row[recipe.item_field],
                        row[recipe.time_field],
                    )
                    if (
                        not isinstance(user, str)
                        or not user.strip()
                        or not isinstance(item, str)
                        or not item.strip()
                    ):
                        raise ValueError("Invalid source ID")
                    if recipe.name == "yelp":
                        date = datetime.fromisoformat(ts)
                        date = (
                            date.replace(tzinfo=timezone.utc)
                            if date.tzinfo is None
                            else date.astimezone(timezone.utc)
                        )
                        if date.microsecond:
                            raise ValueError("Yelp timestamp is not an integral second")
                        ts = int(date.timestamp())
                    if type(ts) is not int:
                        raise ValueError("Timestamp must be an integer")
                    rows.append((user, item, ts))
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{path}: invalid row {line}") from exc
        frame = pl.DataFrame(
            rows,
            schema=[
                (recipe.user_field, pl.String),
                (recipe.item_field, pl.String),
                (recipe.time_field, pl.Int64),
            ],
            orient="row",
        )
    counts = {"raw_rows": frame.height}
    if recipe.interaction == "listen_plus":
        if "event_type" in frame.columns:
            frame = frame.filter(pl.col("event_type") == "listen")
        counts["listen_rows"] = frame.height
        frame = frame.filter(pl.col("played_ratio_pct") >= 50)
    counts["selected_rows"] = frame.height
    frame = frame.select(
        pl.col(recipe.user_field).alias("uid"),
        pl.col(recipe.item_field).alias("item_id"),
        pl.col(recipe.time_field).alias("timestamp"),
    )
    if any(frame[c].null_count() for c in frame.columns):
        raise ValueError(f"Null IDs/timestamps in {path}")
    for c in ["uid", "item_id"]:
        if frame[c].dtype == pl.String and frame.filter(pl.col(c).str.strip_chars() == "").height:
            raise ValueError(f"Empty IDs in {path}")
    if recipe.original_users:
        frame = frame.cast({"uid": pl.Int64, "item_id": pl.Int64})
    if not frame["timestamp"].dtype.is_integer():
        raise ValueError("Timestamp must have integer type")
    frame = frame.with_columns(pl.col("timestamp").cast(pl.Int64, strict=True))
    return frame, counts
