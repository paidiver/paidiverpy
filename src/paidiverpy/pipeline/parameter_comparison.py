"""Core parameter-grid comparison engine."""

import copy
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field
from itertools import product
from pathlib import Path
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
from paidiverpy.utils import formating_html

if TYPE_CHECKING:
    from IPython.display import HTML
    from paidiverpy.pipeline.pipeline import Pipeline

SUPPORTED_TARGETS = {
    ColourLayer: COLOUR_LAYER_METHODS,
    ConvertLayer: CONVERT_LAYER_METHODS,
}
STEP_WITH_PARAMS = 3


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


@dataclass
class ParameterComparisonResult:
    """Structured, UI-independent results from a parameter comparison."""

    name: str
    strategy: str
    steps: tuple[StepComparisonResult, ...] = field(repr=False)
    _pipeline: "Pipeline" = field(repr=False)
    _pipeline_signature: tuple[tuple[str, type, str | None], ...] = field(repr=False)
    _selections: dict[int, int] = field(default_factory=dict, repr=False)

    @property
    def results_(self) -> tuple[StepComparisonResult, ...]:
        """Expose generated step results using a fitted-result naming convention."""
        return self.steps

    @property
    def selected_params_(self) -> dict[str, dict[str, Any]]:
        """Return a copy of the parameters manually selected for each step."""
        selected: dict[str, dict[str, Any]] = {}
        for step_index, combination_id in self._selections.items():
            step = self._step_by_index(step_index)
            selected[step.step_name] = copy.deepcopy(step.combinations[combination_id].parameters)
        return selected

    def select(self, step: str | int, combination: int) -> "ParameterComparisonResult":
        """Select one successful combination for a compared step."""
        step_result = self._resolve_step(step)
        if combination < 0 or combination >= len(step_result.combinations):
            msg = f"Combination {combination} does not exist for step '{step_result.step_name}'"
            raise ValueError(msg)
        candidate = step_result.combinations[combination]
        if not candidate.succeeded:
            msg = f"Combination {combination} for step '{step_result.step_name}' failed and cannot be selected"
            raise ValueError(msg)
        self._selections[step_result.step_index] = combination
        return self

    def get_parameters(self, step: str | int, combination: int | None = None) -> dict[str, Any]:
        """Return parameters for a combination or the current selection."""
        step_result = self._resolve_step(step)
        if combination is None:
            combination = self._selections.get(step_result.step_index)
            if combination is None:
                msg = f"No combination has been selected for step '{step_result.step_name}'"
                raise ValueError(msg)
        if combination < 0 or combination >= len(step_result.combinations):
            msg = f"Combination {combination} does not exist for step '{step_result.step_name}'"
            raise ValueError(msg)
        return copy.deepcopy(step_result.combinations[combination].parameters)

    def apply(self) -> "Pipeline":
        """Apply selected parameters and invalidate downstream cached outputs."""
        if not self._selections:
            msg = "Select at least one parameter combination before applying the comparison"
            raise ValueError(msg)
        current_signature = self.pipeline_signature(self._pipeline)
        if current_signature != self._pipeline_signature:
            msg = "The pipeline structure or step modes changed after this comparison was created"
            raise ValueError(msg)

        earliest = min(self._selections)
        updated_config = copy.deepcopy(self._pipeline.config)
        updated_steps = copy.deepcopy(self._pipeline.steps)
        for step_index, combination_id in sorted(self._selections.items()):
            name, step_class, step_params = self._pipeline._get_steps_params(self._pipeline.steps[step_index])  # noqa: SLF001
            updated = copy.deepcopy(step_params)
            updated["params"] = self.get_parameters(step_index, combination_id)
            updated_config.add_step(step_index - 1, updated, validate=True, step_class=step_class)
            updated_steps[step_index] = (name, step_class, updated)

        self._pipeline.config = updated_config
        self._pipeline.steps = updated_steps

        if self._pipeline.images.images:
            self._pipeline.metadata.metadata.loc[self._pipeline.metadata.metadata["flag"] > earliest, "flag"] = 0
            self._pipeline.images.remove_steps_by_order(earliest)
            self._pipeline.runned_steps = earliest - 1
        return self._pipeline

    def export_images(
        self,
        output_path: str | Path | None = None,
        image_format: str = "png",
        combinations: str = "all",
    ) -> None:
        """Export full-resolution comparison images using :class:`ImagesLayer`.

        Args:
            output_path: Export root. By default, use the configured output path
                and create a directory named after this comparison.
            image_format: Image format accepted by ``ImagesLayer.save``.
            combinations: Export ``"all"`` successful combinations or only
                combinations chosen with :meth:`select`.
        """
        exports = self._resolve_exports(combinations)
        export_root = self._export_root(output_path)
        total = sum(self._image_count(candidate.images) for _, candidate in exports)
        if total == 0:
            msg = "No generated comparison images are available to export"
            raise ValueError(msg)

        started = perf_counter()
        completed_before = 0
        self._pipeline._emit_event(RunEvent(type="save_started", phase="image_saving"))  # noqa: SLF001
        try:
            for step, candidate in exports:
                images = self._images_layer(candidate.images)
                candidate_total = self._image_count(candidate.images)

                def emit_progress(
                    completed: int,
                    _total: int,
                    _elapsed: float,
                    *,
                    offset: int = completed_before,
                    step_index: int = step.step_index,
                    step_name: str = step.step_name,
                ) -> None:
                    elapsed = perf_counter() - started
                    overall_completed = offset + completed
                    remaining = None
                    if overall_completed > 0 and overall_completed < total:
                        remaining = (total - overall_completed) * elapsed / overall_completed
                    self._pipeline._emit_event(  # noqa: SLF001
                        RunEvent(
                            type="progress",
                            phase="image_saving",
                            step_index=step_index,
                            step_name=step_name,
                            completed=overall_completed,
                            total=total,
                            unit="images",
                            elapsed_seconds=elapsed,
                            estimated_remaining_seconds=remaining,
                        )
                    )

                if self._pipeline.event_callback is not None or self._pipeline._progress_observer is not None:  # noqa: SLF001
                    images.progress_callback = emit_progress
                images.save(
                    config=self._pipeline.config,
                    output_path=self._join_output_path(
                        export_root,
                        f"{step.step_index}-{self._safe_path_part(step.step_name)}",
                        f"combination_{candidate.combination_id:03d}",
                    ),
                    image_format=image_format,
                    client=self._pipeline.client,
                    n_jobs=self._pipeline.n_jobs,
                    use_dask=self._pipeline.use_dask,
                )
                completed_before += candidate_total
        except Exception as exc:
            self._pipeline._emit_event(  # noqa: SLF001
                RunEvent(
                    type="save_failed",
                    phase="image_saving",
                    duration_seconds=perf_counter() - started,
                    message=str(exc) or type(exc).__name__,
                )
            )
            raise
        self._pipeline._emit_event(  # noqa: SLF001
            RunEvent(
                type="save_completed",
                phase="image_saving",
                duration_seconds=perf_counter() - started,
                message=f"Saved comparison images to {export_root}",
            )
        )

    def export_report(self, output_path: str | Path | None = None) -> None:
        """Export an HTML report containing all comparison results and selections.

        Args:
            output_path: HTML file to create. By default, write ``report.html``
                inside the comparison's configured output directory.
        """
        from paidiverpy.utils.report import export_comparison_report  # noqa: PLC0415

        if output_path is None:
            output_path = self._join_output_path(
                self._pipeline.config.general.output_path,
                self._safe_path_part(self.name),
                "report.html",
            )
        if str(output_path).startswith(("http://", "https://", "s3://")):
            msg = "HTML reports currently require a local output path"
            raise ValueError(msg)
        export_comparison_report(self, output_path)

    def _resolve_exports(self, combinations: str) -> list[tuple[StepComparisonResult, CombinationResult]]:
        if combinations not in {"all", "selected"}:
            msg = "combinations must be either 'all' or 'selected'"
            raise ValueError(msg)
        if combinations == "selected" and not self._selections:
            msg = "Select at least one parameter combination before exporting selected images"
            raise ValueError(msg)

        exports = []
        for step in self.steps:
            candidates = step.combinations
            if combinations == "selected":
                combination_id = self._selections.get(step.step_index)
                candidates = () if combination_id is None else (step.combinations[combination_id],)
            exports.extend((step, candidate) for candidate in candidates if candidate.succeeded and candidate.images is not None)
        return exports

    def _export_root(self, output_path: str | Path | None) -> str | Path:
        if output_path is not None:
            return output_path
        return self._join_output_path(self._pipeline.config.general.output_path, self._safe_path_part(self.name))

    @staticmethod
    def _join_output_path(root: str | Path, *parts: str) -> str | Path:
        if str(root).startswith(("http://", "https://", "s3://")):
            return "/".join((str(root).rstrip("/"), *(part.strip("/") for part in parts)))
        return Path(root).joinpath(*parts)

    @staticmethod
    def _safe_path_part(value: str) -> str:
        sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
        return sanitized or "comparison"

    @staticmethod
    def _image_count(images: xr.Dataset | None) -> int:
        if images is None or "images" not in images:
            return 0
        return int(images["images"].sizes.get("filename", 0))

    @staticmethod
    def _images_layer(dataset: xr.Dataset | None) -> ImagesLayer:
        if dataset is None:
            msg = "No generated comparison images are available to export"
            raise ValueError(msg)
        layer = ImagesLayer()
        stale_coords = [coord for coord in dataset.coords if coord.rsplit("_", 1)[-1].isdigit()]
        layer.add_step("comparison", dataset.drop_vars(stale_coords), {}, track_changes=False)
        return layer

    def display(self) -> "HTML":
        """Return a rich notebook display for original and candidate images."""
        return formating_html.parameter_comparison_repr(self, html=True)

    def _repr_html_(self) -> str:
        """Render comparison results automatically in notebooks."""
        return formating_html.parameter_comparison_repr(self)

    def _resolve_step(self, step: str | int) -> StepComparisonResult:
        if isinstance(step, int):
            matches = [result for result in self.steps if result.step_index == step]
        else:
            matches = [result for result in self.steps if result.step_name == step]
        if not matches:
            msg = f"Step '{step}' is not part of this parameter comparison"
            raise ValueError(msg)
        if len(matches) > 1:
            msg = f"Step name '{step}' is ambiguous; use its pipeline index"
            raise ValueError(msg)
        return matches[0]

    def _step_by_index(self, step_index: int) -> StepComparisonResult:
        return next(step for step in self.steps if step.step_index == step_index)

    @staticmethod
    def pipeline_signature(pipeline: "Pipeline") -> tuple[tuple[str, type, str | None], ...]:
        """Return the step identity and mode used to guard explicit application."""
        return tuple((step[0], step[1], step[2].get("mode") if len(step) == STEP_WITH_PARAMS else None) for step in pipeline.steps)


class ParameterComparison:
    """Run independent parameter grids without mutating the source pipeline."""

    def __init__(self, pipeline: "Pipeline", config: ParameterComparisonConfig):
        self.pipeline = pipeline
        self.config = config

    def run(self) -> ParameterComparisonResult:
        """Run normal prefix steps and compare each configured target independently."""
        started = perf_counter()
        self.pipeline._emit_event(  # noqa: SLF001
            RunEvent(type="comparison_started", phase="parameter_comparison", message=self.config.name)
        )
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
                step_name, step_class, step_params = working._get_steps_params(step)  # noqa: SLF001
                if index in targets:
                    selected = self._select_images(working.images.get_step(last=True), self.config.images)
                    results.append(self._compare_step(working, index, step_name, step_class, step_params, selected, targets[index]))
                self._run_normal_step(working, index, step_name, step_class, step_params)

            result = ParameterComparisonResult(
                name=self.config.name,
                strategy=self.config.strategy,
                steps=tuple(results),
                _pipeline=self.pipeline,
                _pipeline_signature=ParameterComparisonResult.pipeline_signature(self.pipeline),
            )
        except Exception as exc:
            self.pipeline._emit_event(  # noqa: SLF001
                RunEvent(
                    type="comparison_failed",
                    phase="parameter_comparison",
                    duration_seconds=perf_counter() - started,
                    message=str(exc) or type(exc).__name__,
                )
            )
            raise
        self.pipeline._emit_event(  # noqa: SLF001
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
        self.pipeline._emit_event(  # noqa: SLF001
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
            self._completed_combinations += 1
            self._emit_progress(step_index=index, step_name=step_name)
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
