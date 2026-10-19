"""Live search curves in TensorBoard/ClearML and a self-contained HTML report."""

from __future__ import annotations

import html
import json
import math
import os
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

COLORS = ("#2563eb", "#c2410c", "#15803d", "#9333ea", "#be123c")


class SearchReporter:
    def __init__(self, output: Path, state: dict, project: str | None = None):
        from sidrec.experiments.local import start_task

        self.output, self.state = output, state
        self.writer = SummaryWriter(str(output / "events"))
        suffix = "followup" if state.get("followup") else "search"
        self.remote_retry_at = 0.0
        try:
            self.task = start_task(
                state, output, f"{state['dataset']}-{state['model']}-{suffix}", project
            )
        except Exception as error:
            self.task = None
            self.reporting_error("initialize", error)
        self.curves: dict[tuple[str, str, int], dict] = {}
        self.last_snapshot_upload = {}

    def reporting_error(self, operation: str, error: Exception) -> None:
        errors = self.state.setdefault("reporting_errors", [])
        errors.append({"operation": operation, "error_type": type(error).__name__})
        del errors[:-20]
        self.remote_retry_at = time.monotonic() + 300
        print(
            f"ClearML {operation} failed ({type(error).__name__}); local results retained",
            flush=True,
        )

    def remotely(self, operation, *args, **kwargs):
        if time.monotonic() < self.remote_retry_at:
            return None
        try:
            return operation(*args, **kwargs)
        except Exception as error:
            self.reporting_error(getattr(operation, "__name__", "report"), error)
            return None

    def observe(self, label: str, row: dict) -> None:
        if "resume_checkpoint" in row and self.task:
            path = Path(row["resume_checkpoint"]).resolve()
            key = f"{label}-{row.get('stage', 'model')}-resume"
            now = time.monotonic()
            if not path.is_relative_to(self.output.resolve()):
                raise ValueError("Resume artifact is outside this search output")
            if now - self.last_snapshot_upload.get(key, -math.inf) >= 900:
                # Atomic saves replace the source inode; pin this particular snapshot
                # while ClearML reads it, without writing any user-managed S3 objects.
                pinned = path.with_name("upload-resume.pt")
                pinned.unlink(missing_ok=True)
                try:
                    os.link(path, pinned)
                    from sidrec.data.sources import checksum

                    uploaded = self.remotely(
                        self.task.upload_artifact, key, artifact_object=pinned, wait_on_upload=True
                    )
                    if uploaded is not True:
                        raise RuntimeError("ClearML rejected the resume artifact")
                    self.state.setdefault("resume_artifacts", {})[key] = {
                        "sha256": checksum(pinned),
                        "stage": row.get("stage"),
                        "update": row["update"],
                    }
                    self.save()
                    self.remotely(
                        self.task.upload_artifact,
                        "search",
                        artifact_object=self.output / "search.json",
                        wait_on_upload=True,
                    )
                    self.last_snapshot_upload[key] = now
                except Exception as error:
                    print(f"Resume artifact upload failed: {type(error).__name__}", flush=True)
                finally:
                    pinned.unlink(missing_ok=True)
        if "preparation_cache" in row:
            for candidate in self.state["candidates"]:
                if candidate["directory"] == label:
                    candidate.setdefault("reused_preparation", []).append(row)
                    self.save()
                    break
        if "update" not in row:
            return
        step = int(row["update"])
        stage = row.get("stage", "model")
        series = label if stage in {"model", "adapter"} else f"{label}/{stage}"
        values = {
            name: row[name] for name in ("loss", "learning_rate", "gradient_norm") if name in row
        }
        if "validation" in row:
            for scope, metrics in row["validation"]["metrics"].items():
                values.update(
                    {f"validation/{scope}/{key}": value for key, value in metrics.items()}
                )
            key = (label, stage, step)
            self.curves[key] = {"series": series, "stage": stage, **row}
        for metric, value in values.items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                self.writer.add_scalar(f"{metric}/{series}", value, step)
                if self.task:
                    self.remotely(
                        self.task.get_logger().report_scalar, metric, series, value, iteration=step
                    )
        if "validation" in row:
            self.writer.flush()
            self.save()

    def plot(self, metric: str, stage: str) -> str:
        """Small offline monitor chart; raw points also remain in metrics.jsonl/events."""
        series = {}
        for row in self.curves.values():
            if row["stage"] != stage:
                continue
            value = row["validation"]["metrics"]["warm"].get(metric)
            if isinstance(value, (int, float)) and math.isfinite(value):
                series.setdefault(row["series"], []).append((row["effective_passes"], value))
        points = [point for values in series.values() for point in values]
        if not points:
            return ""
        xmax = max(max(x for x, _ in points), 1e-9)
        ymax = max(max(y for _, y in points) * 1.05, 1e-9)
        elements = [
            '<svg viewBox="0 0 640 280" role="img">',
            '<path d="M55 15 V230 H625" fill="none" stroke="#94a3b8"/>',
        ]
        for index in range(5):
            y = 230 - index * 52
            elements.append(f'<text x="5" y="{y + 4}" font-size="11">{ymax * index / 4:.4f}</text>')
        for index in range(5):
            elements.append(
                f'<text x="{55 + index * 142}" y="248" font-size="11">{xmax * index / 4:.2f}</text>'
            )
        elements.append('<text x="260" y="270" font-size="12">Training passes</text>')
        legend = []
        for index, (name, values) in enumerate(sorted(series.items())):
            color = COLORS[index % len(COLORS)]
            coordinates = [(55 + x / xmax * 570, 230 - y / ymax * 208) for x, y in sorted(values)]
            polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in coordinates)
            elements.append(
                f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
            for x, y in coordinates:
                elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5" fill="{color}"/>')
            legend.append(f'<span style="color:{color}">{html.escape(name)}</span>')
        elements.append("</svg>")
        return (
            f"<section><h3>{html.escape(stage)} · warm {html.escape(metric)}</h3>"
            + "".join(elements)
            + " · ".join(legend)
            + "</section>"
        )

    def save(self) -> None:
        text = json.dumps(self.state, indent=2, allow_nan=False) + "\n"
        temporary = self.output / "search.json.tmp"
        temporary.write_text(text)
        temporary.replace(self.output / "search.json")
        rows = []
        for candidate in self.state["candidates"]:
            number = candidate["number"]
            score = f"{candidate['score']:.6f}" if "score" in candidate else "—"
            passes = (
                f"{candidate['best_effective_passes']:.3f}"
                if "best_effective_passes" in candidate
                else "—"
            )
            selected = " ★" if self.state["winner"] == number else ""
            rows.append(
                f'<tr><td><a href="trial-{number:02d}.yaml">{number}{selected}</a></td>'
                f"<td>{candidate['status']}</td><td>{score}</td><td>{passes}</td></tr>"
            )
        plots = "".join(
            self.plot(metric, stage)
            for stage in sorted({row["stage"] for row in self.curves.values()})
            for metric in ("ndcg@10", "recall@10", "ndcg@20", "recall@20")
        )
        final = self.state.get("refit")
        reused_report = (
            '<p><a href="reused-report.html">Original curves for reused candidates</a>. '
            "A reused-checkpoint series shows only its validation reload check.</p>"
            if self.state.get("reused_search", {}).get("report")
            else ""
        )
        test = (
            "<h2>Final refit test</h2><pre>"
            + html.escape(json.dumps(final["test"]["metrics"], indent=2))
            + "</pre>"
            if final
            else ""
        )
        refit_count = self.state["selection"].get("final_refits_per_model_dataset", 1)
        refit_description = (
            "one fresh winning refit" if refit_count == 1 else f"{refit_count} final refits"
        )
        document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Validation search</title>
<style>body{{font:15px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#172033}}
table{{border-collapse:collapse}}td,th{{padding:10px 20px;border-bottom:1px solid #ddd;text-align:left}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:24px}}svg{{width:100%}}pre{{white-space:pre-wrap}}</style>
<h1>{html.escape(self.state["model"])} · {html.escape(self.state["dataset"])}</h1>
<p>Status: {html.escape(self.state["status"])}. {self.state["selection"]["trials_per_model_dataset"]} validation candidates; {refit_description}. Test never selects a candidate.</p>
<table><tr><th>Candidate / config</th><th>Status</th><th>Best warm NDCG@10</th><th>Selected passes</th></tr>{"".join(rows)}</table>
<p>Curves show every validation point. Training loss/LR and all metric cutoffs are in TensorBoard events and per-stage JSONL.</p>
{reused_report}<div class="charts">{plots}</div>{test}<p><a href="search.json">Full selection record</a></p>
<pre>{html.escape(self.state.get("error", ""))}</pre></html>"""
        (self.output / "report.html").write_text(document)

    def close(self) -> None:
        self.writer.close()
        if self.task:
            try:
                for name in ("search.json", "report.html", "winner.yaml"):
                    path = self.output / name
                    if path.exists():
                        self.remotely(
                            self.task.upload_artifact,
                            name=path.stem,
                            artifact_object=path,
                            wait_on_upload=True,
                        )
                if self.state["status"] == "failed":
                    self.remotely(
                        self.task.mark_failed,
                        status_reason=self.state.get("error", "Search failed"),
                    )
            finally:
                try:
                    self.task.close()
                except Exception as error:
                    self.reporting_error("close", error)
                self.save()
