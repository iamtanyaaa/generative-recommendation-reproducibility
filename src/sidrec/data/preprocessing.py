"""Dataset-specific event preparation with a shared output contract."""

import polars as pl

SPLITS = ("train", "validation", "test")
EVENT_COLUMNS = ["uid", "item_id", "timestamp"]
YAMBDA_BOUNDS = {
    "train_end": 25_823_600,
    "validation_start": 25_825_400,
    "validation_end": 25_911_800,
    "test_start": 25_913_600,
}


def core(frame, k, degree="unique_neighbors"):
    """Full-period iterative core. Event degree explicitly counts repeats."""
    history = []
    while k and frame.height:
        edges = frame if degree == "events" else frame.unique(["uid", "item_id"])
        users = edges.group_by("uid").len().filter(pl.col("len") >= k).select("uid")
        items = edges.group_by("item_id").len().filter(pl.col("len") >= k).select("item_id")
        kept = frame.join(users, on="uid", how="semi").join(items, on="item_id", how="semi")
        history.append(
            {
                "events": kept.height,
                "users": kept["uid"].n_unique(),
                "items": kept["item_id"].n_unique(),
            }
        )
        if kept.height == frame.height:
            break
        frame = kept
    return frame, history


def event_split(frame):
    times = frame["timestamp"].sort()
    n = len(times)
    if n < 3:
        raise ValueError("Too few events")
    c1, c2 = int(times[int(0.70 * n)]), int(times[int(0.85 * n)])
    if c1 >= c2:
        raise ValueError("Timestamp ties collapse validation/test boundaries")
    return {
        "train": frame.filter(pl.col("timestamp") < c1),
        "validation": frame.filter((pl.col("timestamp") >= c1) & (pl.col("timestamp") < c2)),
        "test": frame.filter(pl.col("timestamp") >= c2),
    }, {"validation_start": c1, "test_start": c2}


def prepare(frames, recipe):
    stats = {"input_events": sum(f.height for f in frames.values())}
    if recipe.expected_input_events and stats["input_events"] != recipe.expected_input_events:
        raise ValueError(
            f"Expected {recipe.expected_input_events} source events; got {stats['input_events']}"
        )
    base = pl.concat(list(frames.values())).with_row_index("_row")
    if recipe.deduplication == "latest":
        # First source row wins equal timestamps, matching the previous Yelp reader.
        base = (
            base.sort(["timestamp", "_row"], descending=[True, False])
            .unique(["uid", "item_id"], keep="first", maintain_order=True)
            .sort("_row")
        )
    stats["after_deduplication"] = base.height
    base, history = core(base, recipe.k_core, recipe.core_degree)
    stats.update(after_core=base.height, core_iterations=history)
    if not base.height:
        raise ValueError("No events remain")
    items = (
        base.select(pl.col("item_id").alias("raw_item_id"))
        .unique()
        .sort("raw_item_id")
        .with_row_index("item_id", offset=1)
        .with_columns(pl.col("item_id").cast(pl.Int64))
    )
    users = None
    if not recipe.original_users:
        users = (
            base.select(pl.col("uid").alias("raw_user_id"))
            .unique()
            .sort("raw_user_id")
            .with_row_index("uid", offset=1)
            .with_columns(pl.col("uid").cast(pl.Int64))
        )
    if recipe.protocol == "author_splits":
        offset, parts = 0, {}
        for name, frame in frames.items():
            parts[name] = frame.with_row_index("_row", offset=offset)
            offset += frame.height
        boundaries = {"validation_start": 1628643414042, "test_start": 1658002729837}
        stats["gap_events_removed"] = 0
    elif recipe.protocol == "yambda_official":
        b = YAMBDA_BOUNDS
        parts = {
            "train": base.filter(pl.col("timestamp") < b["train_end"]),
            "validation": base.filter(
                (pl.col("timestamp") >= b["validation_start"])
                & (pl.col("timestamp") < b["validation_end"])
            ),
            "test": base.filter(pl.col("timestamp") >= b["test_start"]),
        }
        boundaries = dict(b)
        stats["gap_events_removed"] = base.height - sum(p.height for p in parts.values())
    else:
        parts, boundaries = event_split(base)
        stats["gap_events_removed"] = 0
    train_users = parts["train"].select("uid").unique()
    train_items = parts["train"].select("item_id").unique()
    cold = {}
    for name in SPLITS:
        f = parts[name]
        missing_users = f.join(train_users, on="uid", how="anti")
        warm_users = f.join(train_users, on="uid", how="semi") if recipe.cold_users == "drop" else f
        missing_items = warm_users.join(train_items, on="item_id", how="anti")
        cold[name] = {
            "events_before": f.height,
            "cold_users": missing_users["uid"].n_unique(),
            "cold_user_events": missing_users.height,
            "cold_user_events_removed": f.height - warm_users.height,
            "cold_items": missing_items["item_id"].n_unique(),
            "cold_item_events": missing_items.height,
        }
        f = warm_users.rename({"item_id": "raw_item_id"}).join(items, on="raw_item_id")
        if users is not None:
            f = f.rename({"uid": "raw_user_id"}).join(users, on="raw_user_id")
        parts[name] = (
            f.sort(["uid", "timestamp", "_row"])
            .select(EVENT_COLUMNS)
            .cast({c: pl.Int64 for c in EVENT_COLUMNS})
        )
        if not parts[name].height:
            raise ValueError(f"Empty {name} split")
    stats["cold_filtering"] = cold
    return parts, items, users, boundaries, stats
