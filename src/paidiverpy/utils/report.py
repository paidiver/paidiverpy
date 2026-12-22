"""Standalone HTML reports for pipelines and parameter comparisons."""

from __future__ import annotations
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING
from paidiverpy.utils import formating_html

if TYPE_CHECKING:
    from src.paidiverpy.pipeline.parameter_comparison.parameter_comparison import ParameterComparisonResult
    from paidiverpy.pipeline.pipeline import Pipeline


def export_pipeline_report(pipeline: Pipeline, output_path: str | Path, max_images: int = 12) -> None:
    """Write a pipeline configuration and result report.

    Args:
        pipeline: The pipeline to report on.
        output_path: HTML file to create.
        max_images: Maximum number of preview images shown for each retained step.
    """
    sections = [
        ("Pipeline", formating_html.pipeline_repr(pipeline)),
        ("Configuration", formating_html.config_repr(pipeline.config)),
    ]
    if pipeline.images.steps:
        sections.append(("Processed images", formating_html.images_repr(pipeline.images, max_images=max_images)))
    _write_report(output_path, "PaidiverPy pipeline report", sections)


def export_comparison_report(comparison: ParameterComparisonResult, output_path: str | Path) -> None:
    """Write a parameter-comparison report including candidates and selections."""
    summary = (
        f"<p><strong>Name:</strong> {escape(comparison.name)}</p>"
        f"<p><strong>Strategy:</strong> {escape(comparison.strategy)}</p>"
        f"<p><strong>Compared steps:</strong> {len(comparison.steps)}</p>"
    )
    sections = [
        ("Comparison summary", summary),
        ("Results", formating_html.parameter_comparison_repr(comparison)),
        ("Pipeline configuration", formating_html.config_repr(comparison.pipeline.config)),
    ]
    _write_report(output_path, f"PaidiverPy comparison report: {comparison.name}", sections)


def _write_report(output_path: str | Path, title: str, sections: list[tuple[str, str]]) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f"<section><h2>{escape(heading)}</h2>{body}</section>" for heading, body in sections)
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    body {{ margin: 0 auto; max-width: 1440px; padding: 24px; font-family: Arial, sans-serif; color: #24292f; }}
    header {{ border-bottom: 1px solid #d0d7de; margin-bottom: 24px; }}
    section {{ margin: 28px 0; }}
    section > h2 {{ border-bottom: 1px solid #d8dee4; padding-bottom: 8px; }}
  </style>
</head>
<body>
  <header><h1>{escape(title)}</h1></header>
  {content}
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")
