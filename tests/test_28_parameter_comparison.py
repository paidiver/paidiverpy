"""Tests for parameter-grid comparison core behavior."""

import copy
import pytest
from pydantic import ValidationError
from paidiverpy.config.configuration import Configuration
from paidiverpy.models.parameter_comparison import ComparisonImageSelection
from paidiverpy.models.parameter_comparison import ParameterComparisonConfig
from paidiverpy.models.parameter_comparison import ParameterComparisonStep
from paidiverpy.pipeline import ParameterGrid
from paidiverpy.pipeline import Pipeline

CONFIG_PATH = "tests/config_files/config_parameter_comparison.yml"
EXPECTED_COMBINATIONS = 4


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
