"""Progress instrumentation shared by local Dask execution paths."""

from __future__ import annotations
from time import perf_counter
from typing import TYPE_CHECKING
from typing import Any
from dask.callbacks import Callback

if TYPE_CHECKING:
    from collections.abc import Callable


class DaskProgressCallback(Callback):
    """Translate local Dask task completion into a throttled progress callback."""

    def __init__(self, callback: Callable[[int, int, float], None]) -> None:
        super().__init__()
        self._progress_callback = callback
        self._completed = 0
        self._total = 0
        self._started = 0.0
        self._interval = 1

    def _start(self, dsk: dict[Any, Any]) -> None:
        self._completed = 0
        self._total = len(dsk)
        self._started = perf_counter()
        self._interval = max(1, (self._total + 99) // 100)
        self._progress_callback(0, self._total, 0.0)

    def _posttask(
        self,
        _key: object,
        _result: object,
        _dsk: dict[Any, Any],
        _state: dict[str, Any],
        _worker_id: object,
    ) -> None:
        self._completed += 1
        if self._completed == 1 or self._completed % self._interval == 0 or self._completed == self._total:
            self._progress_callback(self._completed, self._total, perf_counter() - self._started)
