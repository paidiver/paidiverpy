"""Core parameter-grid comparison engine."""

import copy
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
from paidiverpy.pipeline.events import RunEvent
from paidiverpy.pipeline.parameter_comparison.grid import ParameterGrid
from paidiverpy.pipeline.parameter_comparison.result import CombinationResult
from paidiverpy.pipeline.parameter_comparison.result import ComparisonSummary
from paidiverpy.pipeline.parameter_comparison.result import ParameterComparisonResult
from paidiverpy.pipeline.parameter_comparison.result import StepComparisonResult

if TYPE_CHECKING:  # pragma: no cover
    from paidiverpy.pipeline.pipeline import Pipeline

SUPPORTED_TARGETS = {
    ColourLayer: COLOUR_LAYER_METHODS,
    ConvertLayer: CONVERT_LAYER_METHODS,
}


class ParameterComparison:
    """Run independent parameter grids without mutating the source pipeline."""

    def __init__(self, pipeline: "Pipeline", config: ParameterComparisonConfig):
        self.pipeline = pipeline
        self.config = config
        self.summary: ComparisonSummary | None = None

    def run(self) -> ParameterComparisonResult:
        """Run normal prefix steps and compare each configured target independently."""
        started = perf_counter()
        self.pipeline.emit_event(RunEvent(type="comparison_started", phase="parameter_comparison", message=self.config.name))
        try:
            targets = self._resolve_targets()
            self._validate_limits(targets)
            self._total_combinations = sum(len(ParameterGrid(definition.param_grid)) for definition in targets.values())
            self._completed_combinations = 0
            self._progress_started = perf_counter()
            self._emit_progress()
            working = self._isolated_pipeline()
            results: list[StepComparisonResult] = []
            final_target = max(targets)

            for index, step in enumerate(working.steps[: final_target + 1]):
                step_name, step_class, step_params = working.get_steps_params(step)
                if index in targets:
                    selected = self._select_images(working.images.get_step(last=True), self.config.images)
                    results.append(self._compare_step(working, index, step_name, step_class, step_params, selected, targets[index]))
                self._run_normal_step(working, index, step_name, step_class, step_params)

            result = ParameterComparisonResult(
                name=self.config.name,
                strategy=self.config.strategy,
                steps=tuple(results),
                pipeline=self.pipeline,
                _pipeline_signature=ParameterComparisonResult.pipeline_signature(self.pipeline),
            )
        except Exception as exc:
            self.pipeline.emit_event(
                RunEvent(
                    type="comparison_failed",
                    phase="parameter_comparison",
                    duration_seconds=perf_counter() - started,
                    message=str(exc) or type(exc).__name__,
                )
            )
            raise
        self.pipeline.emit_event(
            RunEvent(
                type="comparison_completed",
                phase="parameter_comparison",
                duration_seconds=perf_counter() - started,
                message=self.config.name,
            )
        )
        return result

    def _emit_progress(self, step_index: int | None = None, step_name: str | None = None) -> None:
        elapsed = perf_counter() - self._progress_started
        remaining = None
        if self._completed_combinations > 0 and self._completed_combinations < self._total_combinations:
            remaining = (self._total_combinations - self._completed_combinations) * elapsed / self._completed_combinations
        self.pipeline.emit_event(
            RunEvent(
                type="progress",
                phase="parameter_comparison",
                step_index=step_index,
                step_name=step_name,
                completed=self._completed_combinations,
                total=self._total_combinations,
                unit="combinations",
                elapsed_seconds=elapsed,
                estimated_remaining_seconds=remaining,
            )
        )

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
        """Validate that the parameter comparison is within the configured limits.

        Args:
            targets: Mapping of pipeline step indices to comparison definitions.
        """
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
        """Return the number of images requested by the comparison configuration."""
        selection = self.config.images
        if selection.filenames is not None:
            return len(dict.fromkeys(selection.filenames))
        if selection.indices is not None:
            return len(dict.fromkeys(selection.indices))
        return selection.first or 1

    def _isolated_pipeline(self) -> "Pipeline":
        """Return a copy of the pipeline that can be mutated without affecting the original.

        Returns:
            A copy of the pipeline with its configuration, metadata, steps, and images copied.
        """
        working = copy.copy(self.pipeline)
        working.config = copy.deepcopy(self.pipeline.config)
        working.metadata = copy.deepcopy(self.pipeline.metadata)
        working.steps = copy.deepcopy(self.pipeline.steps)
        working.images = ImagesLayer(output_path=working.config.general.output_path)
        working.runned_steps = -1
        working.event_callback = None
        working.progress_observer = None
        return working

    @staticmethod
    def _select_images(images: xr.Dataset, selection: ComparisonImageSelection) -> xr.Dataset:
        """Return a subset of images based on the comparison configuration.

        Args:
            images: The dataset of images to select from.
            selection: The comparison configuration specifying which images to select.

        Returns:
            A subset of the images dataset based on the selection criteria.

        Raises:
            ValueError: If the selection criteria are invalid or if the requested images do not exist.
        """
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
        """Run a parameter comparison for a single pipeline step.

        Args:
            working: The isolated pipeline to run the comparison on.
            index: The index of the step being compared.
            step_name: The name of the step being compared.
            step_class: The class of the step being compared.
            step_params: The parameters of the step being compared.
            selected: The dataset of images selected for comparison.
            definition: The parameter comparison definition for this step.

        Returns:
            A StepComparisonResult containing the results of the comparison.
        """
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
            self._completed_combinations += 1
            self._emit_progress(step_index=index, step_name=step_name)
        return StepComparisonResult(
            step_index=index,
            step_name=step_name,
            step_type=working.get_step_name(step_class),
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
        """Run a single parameter combination in an isolated pipeline.

        Args:
            working: The isolated pipeline to run the candidate on.
            index: The index of the step being compared.
            step_name: The name of the step being compared.
            step_class: The class of the step being compared.
            step_params: The parameters of the step being compared.
            selected: The dataset of images selected for comparison.
            parameters: The specific parameter combination to run.

        Returns:
            The dataset of images produced by the candidate combination.
        """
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
        """Run a normal pipeline step without parameter comparison.

        Args:
            working: The isolated pipeline to run the step on.
            index: The index of the step being run.
            step_name: The name of the step being run.
            step_class: The class of the step being run.
            step_params: The parameters of the step being run.
        """
        params = copy.deepcopy(step_params)
        params["step_name"] = working.get_step_name(step_class)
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
