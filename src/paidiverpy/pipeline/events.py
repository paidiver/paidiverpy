"""Structured execution events emitted by Paidiverpy pipelines."""

from __future__ import annotations
from dataclasses import asdict
from dataclasses import dataclass
from typing import Any
from typing import Literal
from typing import get_args

ProgressPhase = Literal[
    "metadata",
    "image_loading",
    "step_preparation",
    "image_computation",
    "image_saving",
    "preview_generation",
    "parameter_comparison",
]

_LIFECYCLE_PHASES = {
    "compute_started": "image_computation",
    "compute_completed": "image_computation",
    "compute_failed": "image_computation",
    "image_loading_started": "image_loading",
    "image_loading_completed": "image_loading",
    "image_loading_failed": "image_loading",
    "save_started": "image_saving",
    "save_completed": "image_saving",
    "save_failed": "image_saving",
    "comparison_started": "parameter_comparison",
    "comparison_completed": "parameter_comparison",
    "comparison_failed": "parameter_comparison",
}


@dataclass(frozen=True, slots=True)
class RunEvent:
    """A lifecycle or progress event produced while a pipeline executes.

    Progress events use ``type="progress"`` and provide a phase, completed
    count, and unit. ``total`` is ``None`` when it is unknown. Phase lifecycle
    events identify the phase they start, complete, or fail. Elapsed time is
    measured from the start of the phase, and the estimated remaining time is
    omitted unless it can be estimated reliably. Progress counts describe the
    stated unit (for example, images or Dask tasks), not an inferred unit.
    """

    type: str
    step_index: int | None = None
    step_name: str | None = None
    step_type: str | None = None
    duration_seconds: float | None = None
    message: str | None = None
    phase: ProgressPhase | None = None
    completed: int | None = None
    total: int | None = None
    unit: str | None = None
    elapsed_seconds: float | None = None
    estimated_remaining_seconds: float | None = None

    def __post_init__(self) -> None:
        """Validate progress and phase lifecycle payloads."""
        if self.type == "progress":
            self._validate_progress()
            return

        if self.type in _LIFECYCLE_PHASES:
            expected_phase = _LIFECYCLE_PHASES[self.type]
            if self.phase is not None and self.phase != expected_phase:
                msg = f"Event type '{self.type}' requires phase='{expected_phase}'"
                raise ValueError(msg)
            if (self.type.startswith("image_loading_") or self.type in {"save_failed", "comparison_failed"}) and self.phase is None:
                msg = f"Event type '{self.type}' requires phase='{expected_phase}'"
                raise ValueError(msg)
            if self.type.endswith("_failed") and not self.message:
                msg = f"Event type '{self.type}' requires an error message"
                raise ValueError(msg)
            progress_values = (
                self.completed,
                self.total,
                self.unit,
                self.elapsed_seconds,
                self.estimated_remaining_seconds,
            )
            if any(value is not None for value in progress_values):
                msg = "Progress fields can only be used with type='progress'"
                raise ValueError(msg)
            return

        progress_values = (
            self.phase,
            self.completed,
            self.total,
            self.unit,
            self.elapsed_seconds,
            self.estimated_remaining_seconds,
        )
        if any(value is not None for value in progress_values):
            msg = "Progress fields can only be used with type='progress' or a phase lifecycle event"
            raise ValueError(msg)

    def _validate_progress(self) -> None:
        """Validate fields specific to a progress event."""
        if self.phase is None or self.completed is None or not self.unit or not self.unit.strip():
            msg = "Progress events require phase, completed, and unit"
            raise ValueError(msg)
        if self.phase not in get_args(ProgressPhase):
            msg = f"Unsupported progress phase: {self.phase}"
            raise ValueError(msg)
        if self.completed < 0 or (self.total is not None and self.total < 0):
            msg = "Progress counts cannot be negative"
            raise ValueError(msg)
        if self.total is not None and self.completed > self.total:
            msg = "Progress completed count cannot exceed total"
            raise ValueError(msg)
        if self.elapsed_seconds is not None and self.elapsed_seconds < 0:
            msg = "Progress elapsed time cannot be negative"
            raise ValueError(msg)
        if self.estimated_remaining_seconds is not None and (self.total is None or self.estimated_remaining_seconds < 0):
            msg = "Estimated remaining time requires a known total and cannot be negative"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation without empty fields.

        Returns:
            dict[str, Any]: A dictionary representation of the event.
        """
        return {key: value for key, value in asdict(self).items() if value is not None}
