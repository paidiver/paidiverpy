"""Core parameter-grid comparison engine."""

import copy
import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from time import perf_counter
from typing import TYPE_CHECKING
from typing import Any
import xarray as xr
from pydantic import BaseModel
from paidiverpy.colour_layer import ColourLayer
from paidiverpy.convert_layer import ConvertLayer
from paidiverpy.images_layer import ImagesLayer
from paidiverpy.models.colour_params import COLOUR_LAYER_METHODS
from paidiverpy.models.convert_params import CONVERT_LAYER_METHODS
from paidiverpy.models.parameter_comparison import ComparisonImageSelection
from paidiverpy.models.parameter_comparison import ParameterComparisonConfig
from paidiverpy.models.parameter_comparison import ParameterComparisonStep
from paidiverpy.open_layer import OpenLayer

if TYPE_CHECKING:
    from paidiverpy.pipeline.pipeline import Pipeline

SUPPORTED_TARGETS = {
    ColourLayer: COLOUR_LAYER_METHODS,
    ConvertLayer: CONVERT_LAYER_METHODS,
}


class ParameterGrid:
    """Deterministically generate the Cartesian product of parameter values."""

    def __init__(self, param_grid: dict[str, list[Any]]):
        if not param_grid:
            msg = "Parameter grid cannot be empty"
            raise ValueError(msg)
        empty = [name for name, values in param_grid.items() if not values]
        if empty:
            msg = f"Parameter grid values cannot be empty: {', '.join(empty)}"
            raise ValueError(msg)
        self.param_grid = {name: list(values) for name, values in param_grid.items()}
        self._keys = tuple(sorted(self.param_grid))

    def __len__(self) -> int:
        """Return the number of parameter combinations."""
        return math.prod(len(self.param_grid[key]) for key in self._keys)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield combinations in deterministic parameter-name order."""
        values = (self.param_grid[key] for key in self._keys)
        for combination in product(*values):
            yield dict(zip(self._keys, combination, strict=True))

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return a generated combination by index."""
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        for current, combination in enumerate(self):
            if current == index:
                return combination
        raise IndexError(index)  # pragma: no cover - guarded by bounds check


@dataclass(frozen=True)
class CombinationResult:
    """Output and metadata for one parameter combination."""

    combination_id: int
    parameters: dict[str, Any]
    images: xr.Dataset | None
    duration_seconds: float
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        """Return whether processing completed successfully."""
        return self.error is None


@dataclass(frozen=True)
class StepComparisonResult:
    """Comparison results for one pipeline step."""

    step_index: int
    step_name: str
    step_type: str
    original: xr.Dataset
    combinations: tuple[CombinationResult, ...]


@dataclass(frozen=True)
class ParameterComparisonResult:
    """Structured, UI-independent results from a parameter comparison."""

    name: str
    strategy: str
    steps: tuple[StepComparisonResult, ...]

    @property
    def results_(self) -> tuple[StepComparisonResult, ...]:
        """Expose generated step results using a fitted-result naming convention."""
        return self.steps


class ParameterComparison:
    """Run independent parameter grids without mutating the source pipeline."""

    def __init__(self, pipeline: "Pipeline", config: ParameterComparisonConfig):
        self.pipeline = pipeline
        self.config = config

    def run(self) -> ParameterComparisonResult:
        """Run normal prefix steps and compare each configured target independently."""
        targets = self._resolve_targets()
        self._validate_limits(targets)
        working = self._isolated_pipeline()
        results: list[StepComparisonResult] = []
        final_target = max(targets)

        for index, step in enumerate(working.steps[: final_target + 1]):
            step_name, step_class, step_params = working._get_steps_params(step)  # noqa: SLF001
            if index in targets:
                selected = self._select_images(working.images.get_step(last=True), self.config.images)
                results.append(self._compare_step(working, index, step_name, step_class, step_params, selected, targets[index]))
            self._run_normal_step(working, index, step_name, step_class, step_params)

        return ParameterComparisonResult(name=self.config.name, strategy=self.config.strategy, steps=tuple(results))

    def _resolve_targets(self) -> dict[int, ParameterComparisonStep]:
        targets: dict[int, ParameterComparisonStep] = {}
        names = [step[0] for step in self.pipeline.steps]
        for definition in self.config.steps:
            if isinstance(definition.step, int):
                index = definition.step
                if index < 0 or index >= len(self.pipeline.steps):
                    msg = f"Comparison step index {index} is outside the pipeline"
                    raise ValueError(msg)
            else:
                matches = [index for index, name in enumerate(names) if name == definition.step]
                if not matches:
                    msg = f"Comparison step '{definition.step}' does not exist"
                    raise ValueError(msg)
                if len(matches) > 1:
                    msg = f"Comparison step name '{definition.step}' is ambiguous; use its index"
                    raise ValueError(msg)
                index = matches[0]
            if index == 0:
                msg = "The raw image-loading step cannot be compared"
                raise ValueError(msg)
            if index in targets:
                msg = f"Pipeline step {index} is listed more than once in the comparison"
                raise ValueError(msg)
            step_class = self.pipeline.steps[index][1]
            if step_class not in SUPPORTED_TARGETS:
                msg = f"Parameter comparison currently supports only colour and convert steps, not {step_class.__name__}"
                raise ValueError(msg)
            targets[index] = definition
        return dict(sorted(targets.items()))

    def _validate_limits(self, targets: dict[int, ParameterComparisonStep]) -> None:
        combination_counts = {index: len(ParameterGrid(step.param_grid)) for index, step in targets.items()}
        excessive = {index: count for index, count in combination_counts.items() if count > self.config.max_combinations}
        if excessive:
            details = ", ".join(f"step {index}: {count}" for index, count in excessive.items())
            msg = f"Parameter comparison exceeds max_combinations={self.config.max_combinations} ({details})"
            raise ValueError(msg)
        image_count = self._requested_image_count()
        output_count = sum(combination_counts.values()) * image_count
        if output_count > self.config.max_outputs:
            msg = f"Parameter comparison would generate {output_count} outputs, exceeding max_outputs={self.config.max_outputs}"
            raise ValueError(msg)

    def _requested_image_count(self) -> int:
        selection = self.config.images
        if selection.filenames is not None:
            return len(dict.fromkeys(selection.filenames))
        if selection.indices is not None:
            return len(dict.fromkeys(selection.indices))
        return selection.first or 1

    def _isolated_pipeline(self) -> "Pipeline":
        working = copy.copy(self.pipeline)
        working.config = copy.deepcopy(self.pipeline.config)
        working.metadata = copy.deepcopy(self.pipeline.metadata)
        working.steps = copy.deepcopy(self.pipeline.steps)
        working.images = ImagesLayer(output_path=working.config.general.output_path)
        working.runned_steps = -1
        working.event_callback = None
        working._progress_observer = None  # noqa: SLF001
        return working

    @staticmethod
    def _select_images(images: xr.Dataset, selection: ComparisonImageSelection) -> xr.Dataset:
        if not images or "filename" not in images.coords:
            msg = "No images are available as input to the compared step"
            raise ValueError(msg)
        available = [str(value) for value in images.filename.values.tolist()]
        if selection.filenames is not None:
            requested = list(dict.fromkeys(selection.filenames))
            missing = [name for name in requested if name not in available]
            if missing:
                msg = f"Comparison image filenames do not exist: {', '.join(missing)}"
                raise ValueError(msg)
            positions = [available.index(name) for name in requested]
        elif selection.indices is not None:
            positions = list(dict.fromkeys(selection.indices))
            invalid = [index for index in positions if index < 0 or index >= len(available)]
            if invalid:
                msg = f"Comparison image indices are outside the available range: {invalid}"
                raise ValueError(msg)
        else:
            count = selection.first or 1
            if count > len(available):
                msg = f"Requested the first {count} images, but only {len(available)} are available"
                raise ValueError(msg)
            positions = list(range(count))
        return images.isel(filename=positions).copy(deep=False)

    def _compare_step(
        self,
        working: "Pipeline",
        index: int,
        step_name: str,
        step_class: type,
        step_params: dict[str, Any],
        selected: xr.Dataset,
        definition: ParameterComparisonStep,
    ) -> StepComparisonResult:
        mode = step_params.get("mode")
        methods = SUPPORTED_TARGETS[step_class]
        if mode not in methods:
            msg = f"Mode '{mode}' is not supported by {step_class.__name__}"
            raise ValueError(msg)
        param_class = methods[mode]["params"]
        unknown = sorted(set(definition.param_grid) - set(param_class.model_fields))
        if unknown:
            msg = f"Unknown parameters for step '{step_name}': {', '.join(unknown)}"
            raise ValueError(msg)
        configured = step_params.get("params") or {}
        if isinstance(configured, BaseModel):
            configured = configured.model_dump()

        validated: list[dict[str, Any]] = []
        for candidate in ParameterGrid(definition.param_grid):
            merged = {**configured, **candidate}
            validated.append(param_class(**merged).model_dump())

        combinations = []
        for combination_id, parameters in enumerate(validated):
            started = perf_counter()
            try:
                output = self._run_candidate(working, index, step_name, step_class, step_params, selected, parameters)
                error = None
            except Exception as exc:  # noqa: BLE001 - failures belong to individual combinations
                output = None
                error = str(exc) or type(exc).__name__
            combinations.append(
                CombinationResult(
                    combination_id=combination_id,
                    parameters=parameters,
                    images=output,
                    duration_seconds=perf_counter() - started,
                    error=error,
                )
            )
        return StepComparisonResult(
            step_index=index,
            step_name=step_name,
            step_type=working._get_step_name(step_class),  # noqa: SLF001
            original=selected,
            combinations=tuple(combinations),
        )

    @staticmethod
    def _run_candidate(
        working: "Pipeline",
        index: int,
        step_name: str,
        step_class: type,
        step_params: dict[str, Any],
        selected: xr.Dataset,
        parameters: dict[str, Any],
    ) -> xr.Dataset:
        context = copy.copy(working)
        context.config = copy.deepcopy(working.config)
        context.metadata = copy.deepcopy(working.metadata)
        context.images = ImagesLayer(output_path=context.config.general.output_path)
        stale_coords = [coord for coord in selected.coords if coord.rsplit("_", 1)[-1].isdigit()]
        comparison_input = selected.drop_vars(stale_coords)
        context.images.add_step("comparison_input", comparison_input, {}, track_changes=True)
        candidate_params = copy.deepcopy(step_params)
        candidate_params["params"] = parameters
        instance = step_class(paidiverpy=context, step_name=step_name, parameters=candidate_params, config_index=index - 1)
        instance.run()
        return context.images.get_step(last=True)

    @staticmethod
    def _run_normal_step(
        working: "Pipeline",
        index: int,
        step_name: str,
        step_class: type,
        step_params: dict[str, Any],
    ) -> None:
        params = copy.deepcopy(step_params)
        params["step_name"] = working._get_step_name(step_class)  # noqa: SLF001
        params["name"] = step_name
        if step_name == "raw":
            instance = step_class(paidiverpy=working, step_name=step_name, parameters=params)
            if isinstance(instance, OpenLayer):
                working.set_metadata(dataset_metadata={"input_path": str(working.config.general.input_path)})
        elif step_class.__name__ == "CustomLayer":
            instance = working.process_custom_algorithm(params, index - 1)
        else:
            instance = step_class(paidiverpy=working, step_name=step_name, parameters=params, config_index=index - 1)
        instance.run()
