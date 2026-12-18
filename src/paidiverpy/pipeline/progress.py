"""Terminal and notebook rendering for pipeline progress events."""

from __future__ import annotations
from threading import RLock
from typing import TYPE_CHECKING
from typing import Any
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from paidiverpy.pipeline.events import RunEvent

_PHASE_LABELS = {
    "image_loading": "Loading images",
    "image_saving": "Saving images",
    "image_computation": "Computing images",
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
        """Update the active bar from a pipeline event."""
        with self._lock:
            if event.type == "progress" and event.phase is not None and event.completed is not None:
                self._update_progress(event)
            elif event.type == "compute_started":
                self._start("image_computation", total=None, unit=None)
            elif event.type in {"compute_completed", "compute_failed", "pipeline_completed", "pipeline_failed"}:
                self._close()

    def close(self) -> None:
        """Close the current progress display, if one is active."""
        with self._lock:
            self._close()

    def _update_progress(self, event: RunEvent) -> None:
        if self._phase != event.phase or self._total != event.total:
            self._start(event.phase or "", total=event.total, unit=event.unit)
        if self._bar is None:
            return
        delta = event.completed - self._completed
        if delta > 0:
            self._bar.update(delta)
        self._completed = event.completed
        if event.total is not None and event.completed >= event.total:
            self._close()

    def _start(self, phase: str, total: int | None, unit: str | None) -> None:
        self._close()
        description = _PHASE_LABELS.get(phase, phase.replace("_", " ").capitalize())
        if total is None:
            self._bar = tqdm(total=None, desc=description, bar_format="{desc}: {elapsed}", leave=False)
        else:
            self._bar = tqdm(total=total, desc=description, unit=unit or "", leave=False)
        self._phase = phase
        self._total = total
        self._completed = 0

    def _close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        self._phase = None
        self._total = None
        self._completed = 0
