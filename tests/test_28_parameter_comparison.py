"""Tests for parameter-grid comparison core behavior."""

import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import xarray as xr
from IPython.display import HTML
from PIL import Image
from pydantic import ValidationError
from paidiverpy.config.configuration import Configuration
from paidiverpy.models.parameter_comparison import ComparisonImageSelection
from paidiverpy.models.parameter_comparison import ParameterComparisonConfig
from paidiverpy.models.parameter_comparison import ParameterComparisonStep
from paidiverpy.pipeline import ParameterGrid
from paidiverpy.pipeline import Pipeline
from paidiverpy.pipeline.parameter_comparison.comparison import ParameterComparison
from paidiverpy.pipeline.parameter_comparison.result import CombinationResult
from paidiverpy.pipeline.parameter_comparison.result import ComparisonSummary
from paidiverpy.pipeline.parameter_comparison.result import ParameterComparisonResult
from paidiverpy.pipeline.parameter_comparison.result import StepComparisonResult

CONFIG_PATH = "tests/config_files/config_parameter_comparison.yml"
DYNAMIC_CONFIG_PATH = "tests/config_files/config_parameter_comparison_dynamic.yml"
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
    with pytest.raises(ValidationError, match=r"filenames.*cannot be empty"):
        ComparisonImageSelection(filenames=[])
    with pytest.raises(ValidationError, match=r"indices.*cannot be empty"):
        ComparisonImageSelection(indices=[])
    with pytest.raises(ValidationError, match=r"param_grid.*cannot be empty"):
        ParameterComparisonStep(step="sharpen", param_grid={})


def test_pipeline_requires_a_parameter_comparison_definition() -> None:
    """Reject comparison execution when neither the call nor configuration defines one."""
    pipeline = Pipeline(config_file_path="tests/config_files/config_simple.yml")

    with pytest.raises(ValueError, match="not defined"):
        pipeline.compare_parameters()


def test_comparison_target_resolution_validation() -> None:
    """Validate indexed, duplicate, ambiguous, and unsupported comparison targets."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)

    outside = ParameterComparisonConfig(name="outside", steps=[{"step": 99, "param_grid": {"alpha": [1.0]}}])
    with pytest.raises(ValueError, match="outside the pipeline"):
        ParameterComparison(pipeline, outside)._resolve_targets()  # noqa: SLF001

    duplicate = ParameterComparisonConfig(
        name="duplicate",
        steps=[
            {"step": 1, "param_grid": {"sigma": [1.0]}},
            {"step": "blur", "param_grid": {"sigma": [2.0]}},
        ],
    )
    with pytest.raises(ValueError, match="listed more than once"):
        ParameterComparison(pipeline, duplicate)._resolve_targets()  # noqa: SLF001

    ambiguous_pipeline = copy.copy(pipeline)
    ambiguous_pipeline.steps = copy.deepcopy(pipeline.steps)
    ambiguous_pipeline.steps[2] = ("blur", *ambiguous_pipeline.steps[2][1:])
    ambiguous = ParameterComparisonConfig(name="ambiguous", steps=[{"step": "blur", "param_grid": {"sigma": [1.0]}}])
    with pytest.raises(ValueError, match="ambiguous"):
        ParameterComparison(ambiguous_pipeline, ambiguous)._resolve_targets()  # noqa: SLF001

    unsupported_pipeline = copy.copy(pipeline)
    unsupported_pipeline.steps = copy.deepcopy(pipeline.steps)
    unsupported_pipeline.steps[1] = ("unsupported", SimpleNamespace, {})
    unsupported = ParameterComparisonConfig(name="unsupported", steps=[{"step": 1, "param_grid": {"value": [1]}}])
    with pytest.raises(ValueError, match="does not support"):
        ParameterComparison(unsupported_pipeline, unsupported)._resolve_targets()  # noqa: SLF001


def test_compare_parameters_supports_library_and_image_custom_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare dynamic library and custom parameters and apply selected values."""
    dependency_calls = []
    monkeypatch.setattr(
        "paidiverpy.pipeline.pipeline.check_and_install_dependencies",
        lambda dependencies, dependencies_path: dependency_calls.append((dependencies, dependencies_path)),
    )
    pipeline = Pipeline(config_file_path=DYNAMIC_CONFIG_PATH)

    comparison = pipeline.compare_parameters()

    assert [step.step_name for step in comparison.steps] == ["library_blur", "min_max_data"]
    assert [len(step.combinations) for step in comparison.steps] == [2, 2]
    assert all(candidate.succeeded for step in comparison.steps for candidate in step.combinations)
    assert dependency_calls == [([], [])]

    comparison.select("library_blur", 1).select("min_max_data", 1).apply()
    assert pipeline.steps[1][2]["params"]["sigmaX"] == SELECTED_SIGMA
    assert pipeline.steps[2][2]["params"]["feature_range"] == "(-1, 1)"


def test_comparison_rejects_dataset_custom_steps() -> None:
    """Reject dataset transforms whose output cannot retain selected-image alignment."""
    pipeline = Pipeline(config_file_path="tests/config_files/custom_layer/config_custom_algorithm_dataset.yml")
    config = ParameterComparisonConfig(name="dataset", steps=[{"step": 2, "param_grid": {"feature_range": ["(0, 1)"]}}])

    with pytest.raises(ValueError, match="Dataset custom steps cannot be compared"):
        pipeline.compare_parameters(config)


def test_comparison_image_selection_branches() -> None:
    """Validate every supported image-selection mechanism."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    config = ParameterComparisonConfig(
        name="indices",
        images={"indices": [0, 0, 1]},
        steps=[{"step": "blur", "param_grid": {"sigma": [1.0]}}],
    )
    engine = ParameterComparison(pipeline, config)

    images = xr.Dataset(
        {"images": (("filename", "y", "x", "channels"), np.zeros((2, 1, 1, 3), dtype=np.uint8))},
        coords={"filename": ["a.png", "b.png"]},
    )
    selected = engine._select_images(images, ComparisonImageSelection(indices=[1, 1]))  # noqa: SLF001
    assert selected.filename.values.tolist() == ["b.png"]
    with pytest.raises(ValueError, match="No images are available"):
        engine._select_images(xr.Dataset(), ComparisonImageSelection())  # noqa: SLF001
    with pytest.raises(ValueError, match="outside the available range"):
        engine._select_images(images, ComparisonImageSelection(indices=[2]))  # noqa: SLF001
    with pytest.raises(ValueError, match=r"only 2.*available"):
        engine._select_images(images, ComparisonImageSelection(first=3))  # noqa: SLF001


def test_configuration_loads_and_exports_parameter_comparisons() -> None:
    """Keep comparison definitions separate from normal step parameters."""
    config = Configuration(config_file_path=CONFIG_PATH)

    assert config.parameter_comparisons is not None
    assert config.parameter_comparisons.name == "processing_comparison"
    exported = config.to_dict(yaml_convert=True)
    assert exported["parameter_comparisons"]["steps"][0]["param_grid"] == {"sigma": [0.5, 1.5]}


def test_compare_parameters_runs_multiple_independent_steps_without_mutating_pipeline() -> None:
    """Run each target grid from its normal input while preserving caller state."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    original_config = copy.deepcopy(pipeline.config.to_dict())
    original_steps = copy.deepcopy(pipeline.steps)

    result = pipeline.compare_parameters()

    assert result.name == "processing_comparison"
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


def test_compare_parameters_validates_step_references() -> None:
    """Reject unknown and unsupported comparison targets."""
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
    comparison = pipeline.compare_parameters()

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
    comparison = pipeline.compare_parameters()

    with pytest.raises(ValueError, match="Select at least one"):
        comparison.apply()
    with pytest.raises(ValueError, match="does not exist"):
        comparison.select("blur", 99)
    with pytest.raises(ValueError, match="not part"):
        comparison.select("missing", 0)

    comparison.select("blur", 0)
    pipeline.steps[1][2]["mode"] = "sharpen"
    with pytest.raises(ValueError, match="structure or target implementation changed"):
        comparison.apply()


def test_comparison_apply_detects_changed_library_implementation() -> None:
    """Do not apply stale parameters after a dynamic target is reconfigured."""
    pipeline = Pipeline(config_file_path=DYNAMIC_CONFIG_PATH)
    comparison = pipeline.compare_parameters().select("library_blur", 0)
    pipeline.steps[1][2]["function"] = "medianBlur"

    with pytest.raises(ValueError, match="target implementation changed"):
        comparison.apply()


def test_comparison_exports_all_or_selected_full_resolution_images(tmp_path: Path) -> None:
    """Delegate comparison exports to ImagesLayer without returning a value."""
    events = []
    pipeline = Pipeline(config_file_path=CONFIG_PATH, event_callback=events.append)
    comparison = pipeline.compare_parameters()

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
    comparison = Pipeline(config_file_path=CONFIG_PATH).compare_parameters()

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

    comparison = pipeline.compare_parameters()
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
    comparison = Pipeline(config_file_path=CONFIG_PATH).compare_parameters()

    with pytest.raises(ValueError, match="local output path"):
        comparison.export_report("s3://bucket/report.html")


def test_comparison_result_summary_and_failed_candidate_validation() -> None:
    """Summarize candidates and reject failed or missing selections."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    original = xr.Dataset(coords={"filename": ["image.png"]})
    successful = CombinationResult(0, {"sigma": 1.0}, original, 0.1234)
    failed = CombinationResult(1, {"sigma": 2.0}, None, 0.25, error="processing failed")
    step = StepComparisonResult(1, "blur", "colour", original, (successful, failed))
    result = ParameterComparisonResult(
        name="unit comparison",
        steps=(step,),
        pipeline=pipeline,
        _pipeline_signature=ParameterComparisonResult.pipeline_signature(pipeline),
    )

    assert successful.succeeded
    assert not failed.succeeded
    assert isinstance(result.summary, ComparisonSummary)
    assert [item.succeeded for item in result.summary] == [True, False]
    assert "summary_comparison" in result.summary._repr_html_()

    with pytest.raises(ValueError, match="failed and cannot be selected"):
        result.select("blur", 1)
    with pytest.raises(ValueError, match="No combination has been selected"):
        result.get_parameters("blur")
    with pytest.raises(ValueError, match="does not exist"):
        result.get_parameters("blur", 4)


def test_comparison_result_helpers_and_ambiguous_steps(tmp_path: Path) -> None:
    """Cover export path helpers, empty datasets, and ambiguous step names."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    original = xr.Dataset(coords={"filename": ["image.png"]})
    candidate = CombinationResult(0, {"sigma": 1.0}, None, 0.1)
    first = StepComparisonResult(1, "same", "colour", original, (candidate,))
    second = StepComparisonResult(2, "same", "colour", original, (candidate,))
    result = ParameterComparisonResult(
        name="<> comparison",
        steps=(first, second),
        pipeline=pipeline,
        _pipeline_signature=ParameterComparisonResult.pipeline_signature(pipeline),
    )

    with pytest.raises(ValueError, match="ambiguous"):
        result.get_parameters("same", 0)
    with pytest.raises(ValueError, match="No generated comparison images"):
        result.export_images(tmp_path)
    with pytest.raises(ValueError, match="No generated comparison images"):
        result._images_layer(None)  # noqa: SLF001

    assert result._image_count(None) == 0  # noqa: SLF001
    assert result._join_output_path("s3://bucket/root/", "/step", "candidate") == "s3://bucket/root/step/candidate"  # noqa: SLF001
    assert result._join_output_path(tmp_path, "step") == tmp_path / "step"  # noqa: SLF001
    assert result._safe_path_part("...") == "comparison"  # noqa: SLF001
    assert result._safe_path_part("my comparison") == "my_comparison"  # noqa: SLF001
    assert result._export_root(tmp_path) == tmp_path  # noqa: SLF001


def test_comparison_candidate_failure_is_retained(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep an individual processing failure in its combination result."""
    pipeline = Pipeline(config_file_path=CONFIG_PATH)
    config = ParameterComparisonConfig(name="failure", steps=[{"step": "blur", "param_grid": {"sigma": [1.0]}}])
    engine = ParameterComparison(pipeline, config)
    working = engine._isolated_pipeline()  # noqa: SLF001
    selected = xr.Dataset(coords={"filename": ["image.png"]})
    _, step_class, step_params = working.get_steps_params(working.steps[1])
    engine._completed_combinations = 0  # noqa: SLF001
    engine._total_combinations = 1  # noqa: SLF001
    engine._progress_started = 0.0  # noqa: SLF001

    def fail_candidate(*_args: object, **_kwargs: object) -> None:
        msg = "candidate failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(engine, "_run_candidate", fail_candidate)
    compared = engine._compare_step(  # noqa: SLF001
        working,
        1,
        "blur",
        step_class,
        step_params,
        selected,
        config.steps[0],
    )

    assert compared.combinations[0].error == "candidate failed"
    assert compared.combinations[0].images is None
