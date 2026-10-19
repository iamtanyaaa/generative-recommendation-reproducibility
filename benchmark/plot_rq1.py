#!/usr/bin/env python3
"""Render the paper’s Yambda repeat/new NDCG decomposition as PNG/PDF.

Consume one metrics.json from benchmark.recommendation_diagnostics.
Popularity and distinct-hit evidence remain in that report, without extra figures.
Requires the optional requirements/analysis.txt dependencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

MISSING = "#e6e6e6"
BLUE = "#3b6fa0"
ORANGE = "#d88b3a"


def value(obj, key):
    x = obj.get(key)
    if x is None:
        return np.nan
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x):
        raise ValueError(f"Expected finite fraction or null for {key}: {x!r}")
    if not 0 <= x <= 1:
        raise ValueError(f"Expected fraction in [0,1] for {key}: {x}")
    return float(x)


def save(fig, directory, name):
    paths = []
    for suffix in ("pdf", "png"):
        path = directory / f"{name}.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(str(path))
    plt.close(fig)
    return paths


def repeat(records, models, dataset, out):
    keys = ("repeat_ndcg_contribution", "novel_ndcg_contribution")
    data = np.array(
        [
            [value(records.get((m, dataset), {}).get("repeat", {}), key) for key in keys]
            for m in models
        ]
    )
    if not np.isfinite(data).any():
        return []
    if any(a + b > 1 + 1e-10 for a, b in data if np.isfinite(a + b)):
        raise ValueError("Repeat and new NDCG contributions exceed 1")
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(7.5, max(3.5, 0.35 * len(models) + 0.9)), layout="constrained"
    )
    titles = ("a  Previously consumed targets", "b  New targets")
    for panel, (ax, color, title) in enumerate(zip(axes, (BLUE, ORANGE), titles)):
        for i, x in enumerate(data[:, panel]):
            if np.isfinite(x):
                ax.barh(i, x, color=color, height=0.62)
            else:
                ax.axhspan(i - 0.31, i + 0.31, color=MISSING, zorder=0)
                ax.text(
                    0.02, i, "—", transform=ax.get_yaxis_transform(), color="#666666", va="center"
                )
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("NDCG@10 contribution")
        ax.grid(axis="x", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
    axes[0].set_yticks(np.arange(len(models)), models)
    axes[0].invert_yaxis()
    for panel, ax in enumerate(axes):
        finite = data[:, panel][np.isfinite(data[:, panel])]
        ax.set_xlim(0, max(float(finite.max()) * 1.1, 0.001) if len(finite) else 0.001)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.suptitle(dataset, fontsize=12, fontweight="bold")
    fig.supxlabel(
        "Different horizontal scales. The two contributions sum to each model's NDCG@10.",
        fontsize=8,
    )
    return save(fig, out, "rq1-repeat-novel")


def plot_input(path, dataset):
    """Read measured contributions without selecting checkpoints by score."""
    from .recommendation_diagnostics import PROTOCOL

    report = json.loads(path.read_text())
    if report.get("protocol") != PROTOCOL or report.get("k") != 10:
        raise ValueError("Expected item diagnostics at k=10")
    if report["dataset"] != dataset:
        raise ValueError(f"Expected {dataset}, got {report['dataset']}")
    records = {}
    for model, result in report["models"].items():
        if result["repeat_analysis"] != "available":
            raise ValueError(f"Repeat/new analysis unavailable for {model}")
        records[model, dataset] = {"repeat": result["means"]}
    if not records:
        raise ValueError("No measured models in report")
    return records


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dataset", default="yambda-50m")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    records = plot_input(args.report, args.dataset)
    models = sorted(model for model, _ in records)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 9,
        }
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = repeat(records, models, args.dataset, args.output_dir)
    manifest = {
        "inputs": [str(args.report.resolve())],
        "outputs": outputs,
        "metric_units": "Raw NDCG@10 contributions, using full-target IDCG.",
    }
    (args.output_dir / "plot-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
