"""Tests for CLI pipeline and parameter-comparison exports."""

import argparse
from pathlib import Path
from unittest.mock import Mock
import pytest
from cli import main as cli


def test_cli_arguments_expose_pipeline_and_comparison_reports() -> None:
    """Parse PR3 options without changing existing CLI defaults."""
    parser = cli.add_arguments(argparse.ArgumentParser())

    args = parser.parse_args(
        [
            "--compare",
            "processing_comparison",
            "--comparison-output",
            "comparison-output",
            "--comparison-format",
            "tiff",
            "--comparison-report",
            "comparison-report.html",
        ]
    )

    assert args.compare == "processing_comparison"
    assert args.comparison_output == "comparison-output"
    assert args.comparison_format == "tiff"
    assert args.comparison_report == "comparison-report.html"


def test_run_comparison_exports_images_and_default_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run a named comparison and route exports through its public API."""
    comparison = Mock()
    pipeline = Mock()
    pipeline.compare_parameters.return_value = comparison
    pipeline.config.general.output_path = tmp_path / "configured-output"
    pipeline.client = None
    monkeypatch.setattr(cli, "Pipeline", Mock(return_value=pipeline))

    output_path = tmp_path / "comparison-output"
    cli.run_comparison(
        "config.yml",
        "processing_comparison",
        output_path=str(output_path),
        image_format="tiff",
        report_path="",
    )

    pipeline.compare_parameters.assert_called_once_with("processing_comparison")
    comparison.export_images.assert_called_once_with(output_path=str(output_path), image_format="tiff")
    comparison.export_report.assert_called_once_with(str(output_path / "report.html"))


def test_run_pipeline_optionally_exports_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Generate a pipeline report after the normal processing and image export."""
    pipeline = Mock()
    pipeline.client = None
    monkeypatch.setattr(cli, "Pipeline", Mock(return_value=pipeline))
    report_path = tmp_path / "pipeline-report.html"

    cli.run_pipeline("config.yml", report_path=str(report_path))

    pipeline.run.assert_called_once_with(close_client=False, save_images=True)
    pipeline.export_report.assert_called_once_with(str(report_path))
