"""Tests for parameter-grid comparison core behavior."""

import copy
from pathlib import Path
import pytest
from IPython.display import HTML
from PIL import Image
from pydantic import ValidationError
from paidiverpy.config.configuration import Configuration
from paidiverpy.models.parameter_comparison import ComparisonImageSelection
from paidiverpy.models.parameter_comparison import ParameterComparisonConfig
from paidiverpy.models.parameter_comparison import ParameterComparisonStep
from paidiverpy.pipeline import ParameterGrid
from paidiverpy.pipeline import Pipeline

CONFIG_PATH = "tests/config_files/config_parameter_comparison.yml"
EXPECTED_COMBINATIONS = 4
SELECTED_SIGMA = 1.5
EXPECTED_ALL_EXPORTS = 4
EXPECTED_SELECTED_EXPORTS = 2


def test_parameter_grid_is_deterministic_and_indexable() -> None:
    """Generate a stable Cartesian product with sequence semantics."""
    grid = ParameterGrid({"beta": [-0.5, 0.0], "alpha": [1.0, 2.0]})

    assert len(grid) == EXPECTED_COMBINATIONS
    assert list(grid) == [
        {"alpha": 1.0, "beta": -0.5},
        {"alpha": 1.0, "beta": 0.0},
        {"alpha": 2.0, "beta": -0.5},
        {"alpha": 2.0, "beta": 0.0},
    ]
    assert grid[0] == {"alpha": 1.0, "beta": -0.5}
    assert grid[-1] == {"alpha": 2.0, "beta": 0.0}
    with pytest.raises(IndexError):
        _ = grid[4]


@pytest.mark.parametrize("grid", [{}, {"alpha": []}])
def test_parameter_grid_rejects_empty_values(grid: dict[str, list[object]]) -> None:
    """Reject grids that cannot produce a candidate."""
    with pytest.raises(ValueError):
        ParameterGrid(grid)


def test_comparison_models_reject_ambiguous_image_selection_and_empty_grid() -> None:
    """Validate structural comparison errors before pipeline execution."""
    with pytest.raises(ValidationError, match="only one"):
        ComparisonImageSelection(filenames=["a.png"], indices=[0])
    with pytest.raises(ValidationError, match="cannot be empty"):
        ParameterComparisonStep(step="sharpen", param_grid={"alpha": []})


def test_configuration_loads_and_exports_parameter_comparisons() -> None:
    """Keep comparison definitions separate from normal step parameters."""
    config = Configuration(config_file_path=CONFIG_PATH)

    assert len(config.parameter_comparisons) == 1
    assert config.parameter_comparisons[0].name == "processing_comparison"
    exported = config.to_dict(yaml_convert=True)
    assert exported["parameter_comparisons"][0]["steps"][0]["param_grid"] == {"sigma": [0.5, 1.5]}


def test_compare_parameters_runs_multiple_independent_steps_without_mutating_pipeline() -> None:
    """Run each target grid from its normal input while preserving caller state."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    original_config = copy.deepcopy(pipeline.config.to_dict())
    original_steps = copy.deepcopy(pipeline.steps)

    result = pipeline.compare_parameters("processing_comparison")

    assert result.name == "processing_comparison"
    assert result.strategy == "independent"
    assert [step.step_name for step in result.results_] == ["blur", "sharpen"]
    assert [len(step.combinations) for step in result.steps] == [2, 2]
    assert all(candidate.succeeded for step in result.steps for candidate in step.combinations)
    assert all(candidate.images is not None for step in result.steps for candidate in step.combinations)
    assert result.steps[0].original.sizes["filename"] == 1
    assert result.steps[1].original.sizes["filename"] == 1
    assert pipeline.config.to_dict() == original_config
    assert pipeline.steps == original_steps
    assert pipeline.images.steps == []
    assert pipeline.runned_steps == -1


def test_compare_parameters_validates_step_references_and_limits() -> None:
    """Reject unknown, unsupported, and accidentally excessive comparisons."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    missing = ParameterComparisonConfig(
        name="missing",
        steps=[{"step": "does-not-exist", "param_grid": {"alpha": [1.0]}}],
    )
    with pytest.raises(ValueError, match="does not exist"):
        pipeline.compare_parameters(missing)

    raw = ParameterComparisonConfig(name="raw", steps=[{"step": 0, "param_grid": {"value": [1]}}])
    with pytest.raises(ValueError, match="raw image-loading"):
        pipeline.compare_parameters(raw)

    excessive = ParameterComparisonConfig(
        name="excessive",
        max_combinations=1,
        steps=[{"step": "blur", "param_grid": {"sigma": [0.5, 1.0]}}],
    )
    with pytest.raises(ValueError, match="max_combinations=1"):
        pipeline.compare_parameters(excessive)


def test_compare_parameters_validates_images_and_parameter_values() -> None:
    """Reject missing images and invalid candidates before returning partial results."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    missing_image = ParameterComparisonConfig(
        name="missing-image",
        images={"filenames": ["missing.png"]},
        steps=[{"step": "blur", "param_grid": {"sigma": [1.0]}}],
    )
    with pytest.raises(ValueError, match="do not exist"):
        pipeline.compare_parameters(missing_image)

    invalid_parameter = ParameterComparisonConfig(
        name="invalid-parameter",
        steps=[{"step": "blur", "param_grid": {"unknown": [1]}}],
    )
    with pytest.raises(ValueError, match="Unknown parameters"):
        pipeline.compare_parameters(invalid_parameter)


def test_comparison_progress_selection_display_and_explicit_apply() -> None:
    """Expose interaction helpers while mutating the pipeline only on apply."""
    events = []
    pipeline = Pipeline(config_file_path=CONFIG_PATH, event_callback=events.append)
    comparison = pipeline.compare_parameters("processing_comparison")

    event_types = [event.type for event in events]
    assert event_types[0] == "comparison_started"
    assert event_types[-1] == "comparison_completed"
    progress = [event for event in events if event.type == "progress" and event.phase == "parameter_comparison"]
    assert [event.completed for event in progress] == list(range(5))
    assert all(event.total == EXPECTED_COMBINATIONS for event in progress)

    assert isinstance(comparison.display(), HTML)
    comparison_html = comparison._repr_html_()
    assert "Original input" in comparison_html
    assert "Combination 0" in comparison_html
    assert "ppy-images-step-header" in comparison_html
    assert "ppy-images-img" in comparison_html
    assert "raise_error" not in comparison_html

    comparison.select("blur", 1).select("sharpen", 0)
    assert comparison.selected_params_["blur"]["sigma"] == SELECTED_SIGMA
    assert comparison.get_parameters("sharpen")["alpha"] == 1.0
    assert "Selected" in comparison._repr_html_()

    pipeline.run()
    comparison.apply()

    assert pipeline.steps[1][2]["params"]["sigma"] == SELECTED_SIGMA
    assert pipeline.steps[2][2]["params"]["alpha"] == 1.0
    assert pipeline.config.steps[0].params.sigma == SELECTED_SIGMA
    assert pipeline.config.steps[1].params.alpha == 1.0
    assert pipeline.images.steps == ["raw"]
    assert pipeline.runned_steps == 0


def test_comparison_selection_and_apply_validation() -> None:
    """Reject missing selections, invalid combinations, and changed pipelines."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    comparison = pipeline.compare_parameters("processing_comparison")

    with pytest.raises(ValueError, match="Select at least one"):
        comparison.apply()
    with pytest.raises(ValueError, match="does not exist"):
        comparison.select("blur", 99)
    with pytest.raises(ValueError, match="not part"):
        comparison.select("missing", 0)

    comparison.select("blur", 0)
    pipeline.steps[1][2]["mode"] = "sharpen"
    with pytest.raises(ValueError, match="structure or step modes changed"):
        comparison.apply()


def test_comparison_exports_all_or_selected_full_resolution_images(tmp_path: Path) -> None:
    """Delegate comparison exports to ImagesLayer without returning a value."""
    events = []
    pipeline = Pipeline(config_file_path=CONFIG_PATH, event_callback=events.append)
    comparison = pipeline.compare_parameters("processing_comparison")

    all_output = tmp_path / "all"
    assert comparison.export_images(output_path=all_output) is None
    all_files = sorted(all_output.rglob("*.png"))
    assert len(all_files) == EXPECTED_ALL_EXPORTS
    assert {path.parent.name for path in all_files} == {"combination_000", "combination_001"}
    assert {path.parent.parent.name for path in all_files} == {"1-blur", "2-sharpen"}
    with Image.open(all_files[0]) as image:
        assert image.size == (
            int(comparison.steps[0].combinations[0].images.original_width.item()),
            int(comparison.steps[0].combinations[0].images.original_height.item()),
        )

    comparison.select("blur", 1).select("sharpen", 0)
    selected_output = tmp_path / "selected"
    comparison.export_images(output_path=selected_output, combinations="selected", image_format="png")
    selected_files = sorted(selected_output.rglob("*.png"))
    assert len(selected_files) == EXPECTED_SELECTED_EXPORTS
    assert {path.parent.name for path in selected_files} == {"combination_000", "combination_001"}

    saving_events = [event for event in events if event.phase == "image_saving"]
    assert [event.type for event in saving_events if event.type != "progress"] == [
        "save_started",
        "save_completed",
        "save_started",
        "save_completed",
    ]
    assert [event.completed for event in saving_events if event.type == "progress"][-1] == EXPECTED_SELECTED_EXPORTS


def test_comparison_export_validates_selection_mode(tmp_path: Path) -> None:
    """Reject unsupported export modes and selected export without choices."""
    comparison = Pipeline(config_file_path=CONFIG_PATH).compare_parameters("processing_comparison")

    with pytest.raises(ValueError, match="either 'all' or 'selected'"):
        comparison.export_images(output_path=tmp_path, combinations="invalid")
    with pytest.raises(ValueError, match="Select at least one"):
        comparison.export_images(output_path=tmp_path, combinations="selected")


def test_pipeline_and_comparison_export_html_reports(tmp_path: Path) -> None:
    """Export portable HTML reports from the pipeline and comparison APIs."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    pipeline_report = tmp_path / "pipeline" / "report.html"
    assert pipeline.export_report(pipeline_report) is None
    pipeline_html = pipeline_report.read_text(encoding="utf-8")
    assert "<!doctype html>" in pipeline_html
    assert "PaidiverPy pipeline report" in pipeline_html
    assert "Configuration" in pipeline_html

    comparison = pipeline.compare_parameters("processing_comparison")
    comparison.select("blur", 1)
    comparison_report = tmp_path / "comparison" / "report.html"
    assert comparison.export_report(comparison_report) is None
    comparison_html = comparison_report.read_text(encoding="utf-8")
    assert "PaidiverPy comparison report: processing_comparison" in comparison_html
    assert "Combination 0" in comparison_html
    assert "Selected" in comparison_html
    assert "data:image/" in comparison_html


def test_comparison_report_rejects_remote_destination() -> None:
    """Keep HTML report writes local until object-store writing is supported."""
    comparison = Pipeline(config_file_path=CONFIG_PATH).compare_parameters("processing_comparison")

    with pytest.raises(ValueError, match="local output path"):
        comparison.export_report("s3://bucket/report.html")
