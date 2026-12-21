"""Terminal and notebook rendering for pipeline progress events."""

from __future__ import annotations
from threading import RLock
from typing import TYPE_CHECKING
from typing import Any
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from paidiverpy.pipeline.events import ProgressPhase
    from paidiverpy.pipeline.events import RunEvent

_PHASE_LABELS = {
    "image_loading": "Loading images",
    "image_saving": "Saving images",
    "image_computation": "Computing images",
    "parameter_comparison": "Comparing parameters",
}


class ProgressObserver:
    """Render pipeline events as terminal or notebook progress bars."""

    def __init__(self) -> None:
        self._bar: Any | None = None
        self._phase: str | None = None
        self._completed = 0
        self._total: int | None = None
        self._lock = RLock()

    def __call__(self, event: RunEvent) -> None:
        """Update the active bar from a pipeline event.

        Args:
            event (RunEvent): The event to process.
        """
        with self._lock:
            if event.type == "progress" and event.phase is not None and event.completed is not None:
                self._update_progress(event)
            elif event.type == "step_started":
                position = f" {event.step_index + 1}" if event.step_index is not None else ""
                tqdm.write(f"Running step{position}: {event.step_name or event.step_type or 'unknown'}")
            elif event.type == "step_completed":
                duration = f" in {event.duration_seconds:.1f}s" if event.duration_seconds is not None else ""
                tqdm.write(f"Completed step: {event.step_name or event.step_type or 'unknown'}{duration}")
            elif event.type == "step_failed":
                detail = f": {event.message}" if event.message else ""
                tqdm.write(f"Failed step: {event.step_name or event.step_type or 'unknown'}{detail}")
            elif event.type in {"compute_started", "image_loading_started", "save_started", "comparison_started"}:
                phase_defaults: dict[str, ProgressPhase] = {
                    "compute_started": "image_computation",
                    "image_loading_started": "image_loading",
                    "save_started": "image_saving",
                    "comparison_started": "parameter_comparison",
                }
                phase = event.phase or phase_defaults[event.type]
                self._start(phase, total=None, unit=None)
            elif event.type in {
                "compute_completed",
                "compute_failed",
                "image_loading_completed",
                "image_loading_failed",
                "save_completed",
                "save_failed",
                "pipeline_completed",
                "pipeline_failed",
                "comparison_completed",
                "comparison_failed",
            }:
                self._close()
                if event.type in {"compute_completed", "image_loading_completed", "save_completed", "comparison_completed"}:
                    phase = {
                        "compute_completed": "image_computation",
                        "image_loading_completed": "image_loading",
                        "save_completed": "image_saving",
                        "comparison_completed": "parameter_comparison",
                    }[event.type]
                    duration = f" in {event.duration_seconds:.1f}s" if event.duration_seconds is not None else ""
                    detail = f" · {event.message}" if event.message else ""
                    tqdm.write(f"Completed {_PHASE_LABELS[phase].lower()}{duration}{detail}")
                elif event.type in {"compute_failed", "image_loading_failed", "save_failed", "comparison_failed"}:
                    phase = {
                        "compute_failed": "image_computation",
                        "image_loading_failed": "image_loading",
                        "save_failed": "image_saving",
                        "comparison_failed": "parameter_comparison",
                    }[event.type]
                    detail = f": {event.message}" if event.message else ""
                    tqdm.write(f"Failed {_PHASE_LABELS[phase].lower()}{detail}")

    def close(self) -> None:
        """Close the current progress display, if one is active."""
        with self._lock:
            self._close()

    def _update_progress(self, event: RunEvent) -> None:
        """Update the active progress bar from a progress event.

        Args:
            event (RunEvent): The progress event to process.
        """
        completed = event.completed
        if completed is None:
            return
        if self._phase != event.phase:
            self._start(event.phase or "", total=event.total, unit=event.unit)
        elif self._total is None and event.total is not None and self._bar is not None:
            self._bar.total = event.total
            self._bar.unit = event.unit or ""
            self._bar.refresh()
            self._total = event.total
        elif self._total != event.total:
            self._start(event.phase or "", total=event.total, unit=event.unit)
        if self._bar is None:
            return
        delta = completed - self._completed
        if delta > 0:
            self._bar.update(delta)
        self._completed = completed
        if event.total is not None and completed >= event.total:
            self._close()

    def _start(self, phase: str, total: int | None, unit: str | None) -> None:
        """Start a new progress bar for a phase.

        Args:
            phase (str): The phase of the pipeline.
            total (int | None): The total number of items to process, or None if unknown.
            unit (str | None): The unit of measurement for the progress bar.
        """
        self._close()
        description = _PHASE_LABELS.get(phase, phase.replace("_", " ").capitalize())
        if total is None:
            self._bar = tqdm(total=None, desc=description, bar_format="{desc}: {elapsed}", leave=True)
        else:
            self._bar = tqdm(total=total, desc=description, unit=unit or "", leave=True)
        self._phase = phase
        self._total = total
        self._completed = 0

    def _close(self) -> None:
        """Close the current progress bar and reset state."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        self._phase = None
        self._total = None
        self._completed = 0
