"""Local figure specifications with optional offline HTML or ClearML reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sidrec.experiments.local import write_json

from .rq2_decoding import SCHEDULES, STRATEGIES


def report(rows, dependencies, output: Path, task=None):
    figures = {}
    dataset_names = [d["identity"]["dataset"] for d in dependencies]
    if len(dataset_names) != len(set(dataset_names)):
        raise ValueError("Report one checkpoint/run per dataset; do not merge checkpoint results")

    def plot(name, traces, layout):
        figures[name] = {"data": traces, "layout": layout}
        write_json(output / "figures.json", figures)
        if task:
            task.get_logger().report_plotly(
                title="RQ2 figures",
                series=name,
                figure={"data": traces, "layout": layout},
                iteration=0,
            )

    colors = ["#1875B8", "#D66A00", "#219164", "#AC5198", "#686868"]
    paths = [((1, 3), (1, 1, 2)), ((2, 2), (2, 1, 1)), ((3, 1), (1, 2, 1))]

    def heatmap(name, matrix, x, y, low, high, title, scale):
        values = [[float(v) if np.isfinite(v) else None for v in row] for row in matrix]
        annotations = [
            {
                "x": x[j],
                "y": y[i],
                "text": f"{v:.3g}" if np.isfinite(v) else "—",
                "showarrow": False,
            }
            for (i, j), v in np.ndenumerate(matrix)
        ]
        plot(
            name,
            [
                {
                    "type": "heatmap",
                    "z": values,
                    "x": x,
                    "y": y,
                    "zmin": low,
                    "zmax": high,
                    "colorscale": scale,
                }
            ],
            {"title": title, "annotations": annotations, "yaxis": {"autorange": "reversed"}},
        )

    # One row per seed for quality; never count the two latency batch sizes twice.
    summaries = []
    datasets = sorted({row["dataset"] for row in rows})
    for dataset in datasets:
        data = [r for r in rows if r["dataset"] == dataset]
        batch_sizes = sorted({r["latency_batch_size"] for r in data})
        quality = [r for r in data if r["latency_batch_size"] == batch_sizes[0]]
        grouped = {}
        for row in quality:
            key = (tuple(row["schedule"]), row["strategy"])
            grouped.setdefault(key, []).append(row)
        for (schedule, strategy), group in grouped.items():
            summary = {
                "dataset": dataset,
                "schedule": list(schedule),
                "strategy": strategy,
                "seeds": [r["seed"] for r in group],
            }
            for metric in ("recall@10", "ndcg@10", "invalid_sid_rate", "ndcg_retention"):
                values = [r[metric] for r in group if r[metric] is not None]
                summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
                summary[f"{metric}_seed_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                )
            summaries.append(summary)

        def path_figure(metric, batch_size=None):
            latency = metric == "decoding_latency_mean_ms"
            source = (
                quality
                if batch_size is None
                else [r for r in data if r["latency_batch_size"] == batch_size]
            )
            traces = []
            layout = {
                "annotations": [],
                "legend": {"orientation": "h", "y": 1.3},
                "margin": {"t": 140, "b": 100},
                "height": 550,
            }
            values = [r[metric] for r in source if r[metric] is not None]
            padding = max((max(values) - min(values)) * 0.15, 0.001) if values else 1
            limits = [min(values) - padding, max(values) + padding] if values else [0, 1]
            for panel, (two, three) in enumerate(paths):
                suffix = str(panel + 1) if panel else ""
                xa, ya = "x" + suffix, "y" + suffix
                lo, hi = panel / 3 + 0.015, (panel + 1) / 3 - 0.025
                layout["xaxis" + suffix] = {
                    "domain": [lo, hi],
                    "anchor": ya,
                    "title": "Decoding steps",
                    "tickvals": [1, 2, 3, 4],
                    "range": [0.8, 4.2],
                }
                layout["yaxis" + suffix] = {
                    "anchor": xa,
                    "range": limits,
                    "title": ("Batch latency (ms)" if latency else metric) if panel == 0 else "",
                    "showticklabels": panel == 0,
                }
                layout["annotations"].append(
                    {
                        "text": f"2 steps: {list(two)}<br>3 steps: {list(three)}",
                        "x": (lo + hi) / 2,
                        "y": 1.13,
                        "xref": "paper",
                        "yref": "paper",
                        "showarrow": False,
                    }
                )
                for i, strategy in enumerate(STRATEGIES):
                    points = []
                    for schedule in ((4,), two, three, (1, 1, 1, 1)):
                        group = [
                            r
                            for r in source
                            if tuple(r["schedule"]) == schedule
                            and r["strategy"] == strategy
                            and r[metric] is not None
                        ]
                        shared = schedule == (4,) and not group
                        if shared:
                            group = [
                                r
                                for r in source
                                if tuple(r["schedule"]) == (4,)
                                and r["strategy"] == "confidence"
                                and r[metric] is not None
                            ]
                        if group:
                            points.append((schedule, group, shared))
                    # Quality at [4] is equivalent. Latency is only a reference: use a
                    # dashed guide without an invented strategy-specific measurement.
                    if latency and len(points) >= 2 and points[0][2]:
                        traces.append(
                            {
                                "type": "scatter",
                                "mode": "lines",
                                "showlegend": False,
                                "name": strategy + " — shared reference guide",
                                "xaxis": xa,
                                "yaxis": ya,
                                "x": [len(p[0]) for p in points[:2]],
                                "y": [
                                    float(np.mean([r[metric] for r in p[1]])) for p in points[:2]
                                ],
                                "line": {"color": colors[i], "dash": "dot", "width": 1.5},
                                "hovertemplate": "Guide from shared [4] latency; not a separate measurement<extra></extra>",
                            }
                        )
                        points = points[1:]
                    traces.append(
                        {
                            "type": "scatter",
                            "mode": "lines+markers",
                            "name": strategy,
                            "legendgroup": strategy,
                            "showlegend": panel == 0,
                            "xaxis": xa,
                            "yaxis": ya,
                            "x": [len(p[0]) for p in points],
                            "y": [float(np.mean([r[metric] for r in p[1]])) for p in points],
                            "text": [
                                f"schedule={list(p[0])}; "
                                + ("shared quality" if p[2] else "measured")
                                for p in points
                            ],
                            "hovertemplate": "%{text}<br>steps=%{x}<br>value=%{y}<extra>%{fullData.name}</extra>",
                            "line": {"color": colors[i], "width": 4 if i == 0 else 2},
                            "marker": {
                                "color": colors[i],
                                "symbol": "circle-open" if i == 0 else "circle",
                                "size": 11 if i == 0 else 6,
                            },
                        }
                    )
            layout["annotations"].append(
                {
                    "text": "Random points = five-seed means. Step 4 shown only when measured.",
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.5,
                    "y": -0.24,
                    "showarrow": False,
                }
            )
            return traces, layout

        def quality_latency_figure(batch_size, with_ci=False):
            source = [
                r
                for r in data
                if r["latency_batch_size"] == batch_size
                and r["decoding_latency_mean_ms"] is not None
            ]
            traces = []
            layout = {
                "annotations": [],
                "legend": {"orientation": "h", "y": 1.3},
                "height": 600,
                "margin": {"t": 140, "b": 110},
            }
            xs = [r["decoding_latency_mean_ms"] for r in source]
            ys = [r["ndcg@10"] for r in source]

            def limits(values):
                if not values:
                    return [0, 1]
                pad = max((max(values) - min(values)) * 0.12, 0.001)
                return [min(values) - pad, max(values) + pad]

            for panel, (two, three) in enumerate(paths):
                suffix = str(panel + 1) if panel else ""
                xa, ya = "x" + suffix, "y" + suffix
                lo, hi = panel / 3 + 0.015, (panel + 1) / 3 - 0.025
                layout["xaxis" + suffix] = {
                    "domain": [lo, hi],
                    "anchor": ya,
                    "title": f"Decoding latency (ms), batch {batch_size}",
                    "range": limits(xs),
                }
                layout["yaxis" + suffix] = {
                    "anchor": xa,
                    "range": limits(ys),
                    "title": "NDCG@10" if panel == 0 else "",
                    "showticklabels": panel == 0,
                }
                layout["annotations"].append(
                    {
                        "text": f"2 steps: {list(two)}<br>3 steps: {list(three)}",
                        "xref": "paper",
                        "yref": "paper",
                        "x": (lo + hi) / 2,
                        "y": 1.13,
                        "showarrow": False,
                    }
                )
                for i, strategy in enumerate(STRATEGIES):
                    points = []
                    for schedule in ((4,), two, three, (1, 1, 1, 1)):
                        group = [
                            r
                            for r in source
                            if tuple(r["schedule"]) == schedule and r["strategy"] == strategy
                        ]
                        if group:
                            points.append((schedule, group))
                    if with_ci:
                        # Show timing uncertainty separately for each fixed seed;
                        # never pool it with between-seed variability.
                        for schedule, group in points:
                            for row in group:
                                lower = row.get("decoding_latency_mean_ci_lower_ms")
                                upper = row.get("decoding_latency_mean_ci_upper_ms")
                                if lower is None or upper is None:
                                    continue
                                mean = row["decoding_latency_mean_ms"]
                                traces.append(
                                    {
                                        "type": "scatter",
                                        "mode": "markers",
                                        "showlegend": False,
                                        "name": f"{strategy}, seed {row['seed']}, {list(schedule)}: timing CI",
                                        "xaxis": xa,
                                        "yaxis": ya,
                                        "x": [mean],
                                        "y": [row["ndcg@10"]],
                                        "marker": {"color": colors[i], "size": 5},
                                        "error_x": {
                                            "type": "data",
                                            "symmetric": False,
                                            "array": [upper - mean],
                                            "arrayminus": [mean - lower],
                                        },
                                    }
                                )
                    if strategy != "confidence" and points:
                        reference = [
                            r
                            for r in source
                            if tuple(r["schedule"]) == (4,) and r["strategy"] == "confidence"
                        ]
                        if reference:
                            pair = [reference, points[0][1]]
                            traces.append(
                                {
                                    "type": "scatter",
                                    "mode": "lines",
                                    "showlegend": False,
                                    "name": strategy + " — reference guide",
                                    "xaxis": xa,
                                    "yaxis": ya,
                                    "x": [
                                        float(np.mean([r["decoding_latency_mean_ms"] for r in g]))
                                        for g in pair
                                    ],
                                    "y": [float(np.mean([r["ndcg@10"] for r in g])) for g in pair],
                                    "line": {"color": colors[i], "dash": "dot", "width": 1.5},
                                    "hovertemplate": "Guide from shared parallel reference; not a separate latency measurement<extra></extra>",
                                }
                            )
                    traces.append(
                        {
                            "type": "scatter",
                            "mode": "lines+markers+text",
                            "name": strategy,
                            "legendgroup": strategy,
                            "showlegend": panel == 0,
                            "xaxis": xa,
                            "yaxis": ya,
                            "x": [
                                float(np.mean([r["decoding_latency_mean_ms"] for r in g]))
                                for _, g in points
                            ],
                            "y": [float(np.mean([r["ndcg@10"] for r in g])) for _, g in points],
                            "text": [str(len(schedule)) for schedule, _ in points],
                            "textposition": "middle center",
                            "textfont": {"color": "white", "size": 10},
                            "customdata": [str(list(schedule)) for schedule, _ in points],
                            "hovertemplate": "schedule=%{customdata}; steps=%{text}<br>latency=%{x} ms<br>NDCG=%{y}<extra>%{fullData.name}</extra>",
                            "marker": {
                                "color": colors[i],
                                "symbol": "circle",
                                "size": 20 if i == 0 else 16,
                            },
                            "line": {"color": colors[i], "width": 4 if i == 0 else 2},
                        }
                    )
            layout["annotations"].append(
                {
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.5,
                    "y": -0.24,
                    "showarrow": False,
                    "text": "Numbers inside circles = decoding steps; higher and left is better.<br>"
                    "Dotted segments guide from shared parallel reference. Random points = seed means. "
                    "Lines follow step order.<br>"
                    + (
                        "Horizontal bars: 95% mean latency CI per fixed seed and batch."
                        if with_ci
                        else "Timing confidence intervals hidden."
                    ),
                }
            )
            return traces, layout

        for metric in ("recall@10", "ndcg@10"):
            traces, layout = path_figure(metric)
            plot(f"figure1_{dataset}_{metric}", traces, layout)
        matrix = np.full((len(SCHEDULES), len(STRATEGIES)), np.nan)
        for i, schedule in enumerate(SCHEDULES):
            for j, strategy in enumerate(STRATEGIES):
                group = grouped.get((schedule, strategy), [])
                if schedule == (4,):
                    group = grouped.get((schedule, "confidence"), [])
                ratios = [r["ndcg_retention"] for r in group if r["ndcg_retention"] is not None]
                if ratios:
                    matrix[i, j] = 100 * (np.mean(ratios) - 1)
        scale = max(float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 0, 1e-6)
        heatmap(
            f"figure2_{dataset}",
            matrix,
            list(STRATEGIES),
            [str(list(s)) for s in SCHEDULES],
            -scale,
            scale,
            f"{dataset}: NDCG@10 change versus original CPD (%); [4] shared",
            "RdBu",
        )
        for batch_size in batch_sizes:
            traces, layout = quality_latency_figure(batch_size)
            plot(f"figure3_{dataset}_bs{batch_size}", traces, layout)
            traces, layout = quality_latency_figure(batch_size, with_ci=True)
            plot(f"figure3_{dataset}_bs{batch_size}_with_ci", traces, layout)
    write_json(output / "seed_summary.json", summaries)
    latency_summaries = []
    keys = {
        (r["dataset"], tuple(r["schedule"]), r["strategy"], r["latency_batch_size"]) for r in rows
    }
    for dataset, schedule, strategy, batch_size in sorted(keys):
        group = [
            r
            for r in rows
            if (r["dataset"], tuple(r["schedule"]), r["strategy"], r["latency_batch_size"])
            == (dataset, schedule, strategy, batch_size)
        ]
        summary = {
            "dataset": dataset,
            "schedule": list(schedule),
            "strategy": strategy,
            "latency_batch_size": batch_size,
            "seeds": [r["seed"] for r in group],
        }
        for metric in ("decoding_latency_mean_ms", "end_to_end_latency_mean_ms", "speedup"):
            values = [r[metric] for r in group if r.get(metric) is not None]
            summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
            summary[f"{metric}_seed_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0 if values else None
            )
        latency_summaries.append(summary)
    write_json(output / "latency_seed_summary.json", latency_summaries)
    # A shared scale across every dataset passed to this report, including directed matrices.
    vmax = max(float(np.max(d["directed"])) for d in dependencies)
    vmax = max(vmax, 1e-12)
    for dep in dependencies:
        dataset = dep["identity"]["dataset"]
        for name in ("symmetric", "directed"):
            matrix = np.asarray(dep[name])
            labels = [f"SID {i + 1}" for i in range(len(matrix))]
            heatmap(
                f"figure4_{dataset}_{name}",
                matrix,
                labels,
                labels,
                0,
                vmax,
                f"{dataset}: {name} validation KL (row reveals i; column predicts j)",
                "Viridis",
            )
    write_json(
        output / "dependency_color_scale.json",
        {"vmin": 0, "vmax": vmax, "datasets": [d["identity"]["dataset"] for d in dependencies]},
    )


def main():
    parser = argparse.ArgumentParser(
        description="Replot multiple datasets with one dependency scale"
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clearml-project")
    parser.add_argument(
        "--html", action="store_true", help="Render standalone offline HTML (requires plotly)"
    )
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Outputs must stay outside the checkout")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, deps = [], []
    for directory in args.runs:
        rows.extend(json.loads((directory / "results.json").read_text()))
        deps.append(json.loads((directory / "dependency.json").read_text()))
    from sidrec.experiments.local import start_task

    task = start_task(
        {"runs": list(map(str, args.runs))},
        args.output,
        "DiffGRM RQ2 paper figures",
        args.clearml_project,
    )
    try:
        report(rows, deps, args.output, task)
        if args.html:
            from plotly.io import to_html

            figures = json.loads((args.output / "figures.json").read_text())
            fragments = [
                to_html(figure, full_html=False, include_plotlyjs=(index == 0))
                for index, figure in enumerate(figures.values())
            ]
            (args.output / "figures.html").write_text(
                "<!doctype html><html><head><meta charset='utf-8'></head><body>"
                + "\n".join(fragments)
                + "</body></html>",
                encoding="utf-8",
            )
        if task:
            for path in args.output.iterdir():
                task.upload_artifact(path.name, artifact_object=path, wait_on_upload=True)
    finally:
        if task:
            task.close()


if __name__ == "__main__":
    main()
