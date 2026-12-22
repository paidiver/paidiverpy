"""Core parameter-grid comparison engine."""

import copy
import re
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from typing import Any
import xarray as xr
from pydantic import Field
from paidiverpy.images_layer import ImagesLayer
from paidiverpy.pipeline.events import RunEvent
from paidiverpy.utils import formating_html
from paidiverpy.utils.base_model import BaseModel

if TYPE_CHECKING:  # pragma: no cover
    from IPython.display import HTML
    from paidiverpy.pipeline.pipeline import Pipeline

STEP_WITH_PARAMS = 3
SIGNATURE_FIELDS = ("mode", "library", "function", "image_param", "result_index", "file_path", "class_name", "processing_type")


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
    steps: tuple[StepComparisonResult, ...] = field(repr=False)
    pipeline: "Pipeline" = field(repr=False)
    _pipeline_signature: tuple[tuple[str, type, tuple[tuple[str, object], ...]], ...] = field(repr=False)
    selections: dict[int, int] = field(default_factory=dict, repr=False)

    @property
    def results_(self) -> tuple[StepComparisonResult, ...]:
        """Expose generated step results using a fitted-result naming convention."""
        return self.steps

    @property
    def summary(self) -> "ComparisonSummary":
        """Set the summary of the comparison.

        This method should be called after the comparison is complete.

        Returns:
            ComparisonSummary: A summary of the comparison results.
        """
        summaries = []
        for step_result in self.results_:
            for candidate in step_result.combinations:
                summaries.append(  # noqa: PERF401 - one model is produced per candidate
                    SummaryResult(
                        step=step_result.step_name,
                        combination=candidate.combination_id,
                        parameters=candidate.parameters,
                        succeeded=candidate.succeeded,
                        duration_seconds=round(candidate.duration_seconds, 3),
                    )
                )
        return ComparisonSummary(summaries)

    @property
    def selected_params_(self) -> dict[str, dict[str, Any]]:
        """Return a copy of the parameters manually selected for each step."""
        selected: dict[str, dict[str, Any]] = {}
        for step_index, combination_id in self.selections.items():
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
        self.selections[step_result.step_index] = combination
        return self

    def get_parameters(self, step: str | int, combination: int | None = None) -> dict[str, Any]:
        """Return parameters for a combination or the current selection."""
        step_result = self._resolve_step(step)
        if combination is None:
            combination = self.selections.get(step_result.step_index)
            if combination is None:
                msg = f"No combination has been selected for step '{step_result.step_name}'"
                raise ValueError(msg)
        if combination < 0 or combination >= len(step_result.combinations):
            msg = f"Combination {combination} does not exist for step '{step_result.step_name}'"
            raise ValueError(msg)
        return copy.deepcopy(step_result.combinations[combination].parameters)

    def apply(self) -> "Pipeline":
        """Apply selected parameters and invalidate downstream cached outputs."""
        if not self.selections:
            msg = "Select at least one parameter combination before applying the comparison"
            raise ValueError(msg)
        current_signature = self.pipeline_signature(self.pipeline)
        if current_signature != self._pipeline_signature:
            msg = "The pipeline structure or target implementation changed after this comparison was created"
            raise ValueError(msg)

        earliest = min(self.selections)
        updated_config = copy.deepcopy(self.pipeline.config)
        updated_steps = copy.deepcopy(self.pipeline.steps)
        for step_index, combination_id in sorted(self.selections.items()):
            name, step_class, step_params = self.pipeline.get_steps_params(self.pipeline.steps[step_index])
            updated = copy.deepcopy(step_params)
            updated["params"] = self.get_parameters(step_index, combination_id)
            updated_config.add_step(step_index - 1, updated, validate=True, step_class=step_class)
            updated_steps[step_index] = (name, step_class, updated)

        self.pipeline.config = updated_config
        self.pipeline.steps = updated_steps

        if self.pipeline.images.images:
            self.pipeline.metadata.metadata.loc[self.pipeline.metadata.metadata["flag"] > earliest, "flag"] = 0
            self.pipeline.images.remove_steps_by_order(earliest)
            self.pipeline.runned_steps = earliest - 1
        return self.pipeline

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
        self.pipeline.emit_event(RunEvent(type="save_started", phase="image_saving"))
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
                    self.pipeline.emit_event(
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

                if self.pipeline.event_callback is not None or self.pipeline.progress_observer is not None:
                    images.progress_callback = emit_progress
                images.save(
                    config=self.pipeline.config,
                    output_path=self._join_output_path(
                        export_root,
                        f"{step.step_index}-{self._safe_path_part(step.step_name)}",
                        f"combination_{candidate.combination_id:03d}",
                    ),
                    image_format=image_format,
                    client=self.pipeline.client,
                    n_jobs=self.pipeline.n_jobs,
                    use_dask=self.pipeline.use_dask,
                )
                completed_before += candidate_total
        except Exception as exc:
            self.pipeline.emit_event(
                RunEvent(
                    type="save_failed",
                    phase="image_saving",
                    duration_seconds=perf_counter() - started,
                    message=str(exc) or type(exc).__name__,
                )
            )
            raise
        self.pipeline.emit_event(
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
                self.pipeline.config.general.output_path,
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
        if combinations == "selected" and not self.selections:
            msg = "Select at least one parameter combination before exporting selected images"
            raise ValueError(msg)

        exports = []
        for step in self.steps:
            candidates = step.combinations
            if combinations == "selected":
                combination_id = self.selections.get(step.step_index)
                candidates = () if combination_id is None else (step.combinations[combination_id],)
            exports.extend((step, candidate) for candidate in candidates if candidate.succeeded and candidate.images is not None)
        return exports

    def _export_root(self, output_path: str | Path | None) -> str | Path:
        if output_path is not None:
            return output_path
        return self._join_output_path(self.pipeline.config.general.output_path, self._safe_path_part(self.name))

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
    def pipeline_signature(pipeline: "Pipeline") -> tuple[tuple[str, type, tuple[tuple[str, object], ...]], ...]:
        """Return structural step identities used to guard explicit application."""
        return tuple(
            (
                step[0],
                step[1],
                tuple((field_name, step[2].get(field_name)) for field_name in SIGNATURE_FIELDS) if len(step) == STEP_WITH_PARAMS else (),
            )
            for step in pipeline.steps
        )


class SummaryResult(BaseModel):
    """Summary of a parameter comparison result."""

    step: str | int = Field(description="Pipeline step name or zero-based index")
    combination: int = Field(description="Zero-based index of the selected combination")
    parameters: dict[str, Any] = Field(description="Selected parameters for the step")
    succeeded: bool = Field(description="Whether the selected combination succeeded")
    duration_seconds: float = Field(description="Duration of the selected combination in seconds")


class ComparisonSummary(list[SummaryResult]):
    """Summary of a parameter comparison result."""

    def _repr_html_(self) -> str:
        """Render comparison summary automatically in notebooks."""
        return formating_html.list_repr(self, "summary_comparison")
