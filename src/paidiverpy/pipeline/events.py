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
]


@dataclass(frozen=True, slots=True)
class RunEvent:
    """A lifecycle or progress event produced while a pipeline executes.

    Progress events use ``type="progress"`` and provide a phase, completed
    count, and unit. ``total`` is ``None`` when it is unknown. Elapsed time is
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
        """Validate progress payloads while keeping lifecycle events unchanged."""
        if self.type == "progress":
            self._validate_progress()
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
            msg = "Progress fields can only be used with type='progress'"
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
        """Return a JSON-serializable representation without empty fields."""
        return {key: value for key, value in asdict(self).items() if value is not None}
