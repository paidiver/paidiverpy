"""Tests for the optional dashboard's pure API behavior."""

import json
from pathlib import Path
from unittest.mock import Mock
import pytest
from paidiverpy.dashboard import run
from paidiverpy.dashboard.registry import dashboard_registry

SELECTED_SIGMA = 1.5


def test_run_reports_missing_optional_gui_dependencies(monkeypatch: pytest.MonkeyPatch):
    """The dashboard startup error identifies missing GUI dependencies and install steps."""
    monkeypatch.setattr("paidiverpy.dashboard.find_spec", lambda module: None if module == "fastapi" else object())

    with pytest.raises(RuntimeError, match="fastapi") as error:
        run()

    assert "python -m pip install 'paidiverpy[gui]'" in str(error.value)


def test_registry_exposes_all_core_step_categories():
    """The visual step picker follows all built-in processing registries."""
    registry = dashboard_registry()
    categories = {item["name"] for item in registry["categories"]}
    assert categories == {"position", "sampling", "convert", "colour", "custom", "library"}
    assert any(field["name"] == "sample_data" for field in registry["general"])


def test_registry_exposes_mode_defaults():
    """Pydantic defaults are retained in generated dashboard forms."""
    registry = dashboard_registry()
    colour = next(item for item in registry["categories"] if item["name"] == "colour")
    grayscale = next(item for item in colour["modes"] if item["name"] == "grayscale")
    defaults = {field["name"]: field["default"] for field in grayscale["fields"]}
    assert defaults["method"] == "opencv"
    assert defaults["invert_colours"] is False


def test_sample_data_is_a_nullable_select():
    """Users can choose a bundled sample or provide their own input paths."""
    registry = dashboard_registry()
    sample_data = next(field for field in registry["general"] if field["name"] == "sample_data")

    assert sample_data["type"] == "select"
    assert sample_data["nullable"] is True
    assert "benthic_csv" in sample_data["options"]


def test_registry_exposes_general_sampling_and_conversion():
    """Loading-time processing options are available to the visual builder."""
    registry = dashboard_registry()
    categories = {item["name"] for item in registry["general_steps"]}

    assert categories == {"sampling", "convert"}
    assert all(item["modes"] for item in registry["general_steps"])


def test_registry_exposes_custom_algorithm_fields():
    """Custom algorithms can be configured from the visual builder."""
    registry = dashboard_registry()
    custom = next(item for item in registry["categories"] if item["name"] == "custom")
    fields = {field["name"] for field in custom["modes"][0]["fields"]}

    assert {"file_path", "class_name", "processing_type", "dependencies", "params"} <= fields


def test_comparison_selection_and_application_update_pipeline_config(tmp_path: Path) -> None:
    """Resolve dashboard selections from isolated comparison result files."""
    from paidiverpy.dashboard import app as dashboard_module  # noqa: PLC0415

    run_id = "comparisontest"
    preview_path = tmp_path / "previews"
    preview_path.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "general:\n"
        "  sample_data: plankton_csv\n"
        "  output_path: output\n"
        "steps:\n"
        "  - colour:\n"
        "      name: blur\n"
        "      mode: gaussian_blur\n"
        "      params:\n"
        "        sigma: 1.0\n",
        encoding="utf-8",
    )
    result = {
        "name": "processing",
        "steps": [
            {
                "index": 1,
                "name": "blur",
                "type": "colour",
                "original": [],
                "combinations": [
                    {"id": 0, "parameters": {"sigma": 0.5}, "duration_seconds": 0.1, "error": None, "images": []},
                    {
                        "id": 1,
                        "parameters": {"sigma": SELECTED_SIGMA},
                        "duration_seconds": 0.1,
                        "error": None,
                        "images": [],
                    },
                ],
            }
        ],
    }
    (preview_path / "comparison.json").write_text(json.dumps(result), encoding="utf-8")
    dashboard_module.runs[run_id] = {
        "kind": "comparison",
        "config_path": config_path,
        "preview_path": preview_path,
        "comparison_name": "processing",
        "selections": {},
    }
    try:
        selected = dashboard_module.select_comparison_result(
            run_id,
            dashboard_module.ComparisonSelectionPayload(step=1, combination=1),
        )
        applied = dashboard_module.apply_comparison_results(run_id)
    finally:
        dashboard_module.runs.pop(run_id, None)

    assert selected["selections"] == {"1": 1}
    assert applied["config"]["steps"][0]["colour"]["params"]["sigma"] == SELECTED_SIGMA


def test_dashboard_pipeline_report_starts_isolated_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Expose normal pipeline report generation from the dashboard."""
    from paidiverpy.dashboard import app as dashboard_module  # noqa: PLC0415

    run_id = "pipelinereport"
    config_path = tmp_path / "config.yaml"
    config_path.write_text("general: {}", encoding="utf-8")
    dashboard_module.runs[run_id] = {"config_path": config_path, "preview_path": tmp_path / "previews"}
    process = Mock()
    monkeypatch.setattr(dashboard_module.subprocess, "Popen", Mock(return_value=process))
    thread = Mock()
    monkeypatch.setattr(dashboard_module.threading, "Thread", Mock(return_value=thread))
    monkeypatch.setattr(dashboard_module, "OUTPUT_DIR", tmp_path / "outputs")
    try:
        response = dashboard_module.export_pipeline_report(run_id)
        export = dashboard_module.exports[response["export_id"]]
    finally:
        dashboard_module.runs.pop(run_id, None)
        if "response" in locals():
            dashboard_module.exports.pop(response["export_id"], None)

    command = dashboard_module.subprocess.Popen.call_args.args[0]
    assert "--report" in command
    assert export["output_path"].endswith("pipeline-report.html")
    thread.start.assert_called_once()


def test_dashboard_static_ui_exposes_comparison_and_report_controls() -> None:
    """Keep the PR4 browser controls packaged with the dashboard."""
    from paidiverpy.dashboard import app as dashboard_module  # noqa: PLC0415

    html = (dashboard_module.STATIC_DIR / "index.html").read_text(encoding="utf-8")
    javascript = (dashboard_module.STATIC_DIR / "js" / "app.js").read_text(encoding="utf-8")

    assert 'data-tab="comparison"' in html
    assert 'id="comparison-editor"' in html
    assert 'id="save-report"' in html
    assert 'id="save-summary-report"' in html
    assert 'id="export-comparison"' in html
    assert "/api/comparisons/run" in javascript
    assert '["colour", "convert", "library", "custom"]' in javascript
    assert 'item.data.processing_type ?? "image"' in javascript
    assert "/report`" in javascript
    assert "max_combinations" not in javascript
    assert "max_outputs" not in javascript


def test_comparison_demo_is_valid_and_exposes_independent_grids() -> None:
    """Offer a ready-to-run comparison from the dashboard demo gallery."""
    from paidiverpy.dashboard import app as dashboard_module  # noqa: PLC0415

    config = dashboard_module.demo("comparison")
    issues = dashboard_module._validate(config)  # noqa: SLF001

    assert issues == []
    comparison = config["parameter_comparisons"]
    assert comparison["name"] == "processing_comparison"
    assert [step["step"] for step in comparison["steps"]] == ["Gaussian blur", "Sharpen"]
