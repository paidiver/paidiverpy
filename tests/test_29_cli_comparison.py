"""Tests for CLI pipeline and parameter-comparison exports."""

import argparse
from pathlib import Path
from unittest.mock import Mock
import pytest
from cli import main as cli


def test_cli_arguments_share_output_format_and_report() -> None:
    """Use the same output and report options for both CLI workflows."""
    parser = cli.add_arguments(argparse.ArgumentParser())

    args = parser.parse_args(
        [
            "--compare",
            "--output-format",
            "tiff",
            "--report",
            "report.html",
        ]
    )

    assert args.compare is True
    assert args.output_format == "tiff"
    assert args.report == "report.html"

    defaults = parser.parse_args([])
    assert defaults.output_format == "png"
    assert defaults.report is None
    assert parser.parse_args(["--report"]).report == ""


def test_run_comparison_uses_pipeline_output_and_shared_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Export comparison images to the pipeline output and optionally report."""
    comparison = Mock()
    pipeline = Mock()
    pipeline.compare_parameters.return_value = comparison
    pipeline.config.general.output_path = tmp_path / "configured-output"
    pipeline.client = None
    monkeypatch.setattr(cli, "Pipeline", Mock(return_value=pipeline))

    cli.run_comparison(
        "config.yml",
        output_format="tiff",
        report_path="",
    )

    pipeline.compare_parameters.assert_called_once_with()
    comparison.export_images.assert_called_once_with(output_path=tmp_path / "configured-output", image_format="tiff")
    comparison.export_report.assert_called_once_with(str(tmp_path / "configured-output" / "comparison_report.html"))


def test_run_comparison_does_not_export_report_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Do not create a comparison report unless --report is supplied."""
    comparison = Mock()
    pipeline = Mock()
    pipeline.compare_parameters.return_value = comparison
    pipeline.config.general.output_path = tmp_path
    pipeline.client = None
    monkeypatch.setattr(cli, "Pipeline", Mock(return_value=pipeline))

    cli.run_comparison("config.yml")

    comparison.export_report.assert_not_called()


def test_run_pipeline_optionally_exports_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Generate a pipeline report after the normal processing and image export."""
    pipeline = Mock()
    pipeline.client = None
    monkeypatch.setattr(cli, "Pipeline", Mock(return_value=pipeline))
    report_path = tmp_path / "pipeline-report.html"

    cli.run_pipeline("config.yml", report_path=str(report_path))

    pipeline.run.assert_called_once_with(close_client=False)
    pipeline.save_images.assert_called_once_with(image_format="png")
    pipeline.export_report.assert_called_once_with(str(report_path))


def test_run_pipeline_does_not_export_report_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not create a pipeline report unless --report is supplied."""
    pipeline = Mock()
    pipeline.client = None
    monkeypatch.setattr(cli, "Pipeline", Mock(return_value=pipeline))

    cli.run_pipeline("config.yml", output_format="jpg")

    pipeline.save_images.assert_called_once_with(image_format="jpg")
    pipeline.export_report.assert_not_called()


def test_run_pipeline_resolves_default_report_in_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Place the default pipeline report in the configured output directory."""
    pipeline = Mock()
    pipeline.config.general.output_path = tmp_path / "configured-output"
    pipeline.client = None
    monkeypatch.setattr(cli, "Pipeline", Mock(return_value=pipeline))

    cli.run_pipeline("config.yml", report_path="")

    pipeline.export_report.assert_called_once_with(str(tmp_path / "configured-output" / "pipeline_report.html"))
