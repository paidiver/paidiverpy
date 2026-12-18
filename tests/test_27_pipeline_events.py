"""Unit tests for the pipeline execution event contract."""

from pathlib import Path
from unittest.mock import MagicMock
from unittest.mock import Mock
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from paidiverpy.images_layer import ImagesLayer
from paidiverpy.open_layer.open_layer import OpenLayer
from paidiverpy.pipeline.events import RunEvent
from paidiverpy.pipeline.pipeline import Pipeline
from paidiverpy.pipeline.progress import ProgressObserver


def test_run_event_omits_empty_values() -> None:
    """Event payloads remain compact and directly JSON serializable."""
    event = RunEvent(type="step_completed", step_index=2, step_name="Resize", duration_seconds=1.25)

    assert event.to_dict() == {
        "type": "step_completed",
        "step_index": 2,
        "step_name": "Resize",
        "duration_seconds": 1.25,
    }


def test_progress_event_includes_counts_and_omits_unknown_values() -> None:
    """Progress payloads distinguish unknown totals from completed work."""
    event = RunEvent(
        type="progress",
        phase="image_loading",
        completed=3,
        unit="images",
        elapsed_seconds=4.5,
    )

    assert event.to_dict() == {
        "type": "progress",
        "phase": "image_loading",
        "completed": 3,
        "unit": "images",
        "elapsed_seconds": 4.5,
    }


def test_progress_event_validates_counts_and_eta() -> None:
    """Progress payloads reject impossible counters and unsupported ETAs."""
    with pytest.raises(ValueError, match="cannot exceed total"):
        RunEvent(type="progress", phase="image_loading", completed=2, total=1, unit="images")

    with pytest.raises(ValueError, match="requires a known total"):
        RunEvent(
            type="progress",
            phase="image_computation",
            completed=1,
            unit="tasks",
            estimated_remaining_seconds=2.0,
        )


def test_lifecycle_event_rejects_progress_fields() -> None:
    """Progress-only fields are not added to lifecycle event payloads."""
    with pytest.raises(ValueError, match="only be used"):
        RunEvent(type="step_completed", phase="step_preparation")


def test_progress_observer_updates_and_closes_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    """Terminal and notebook observers advance from event counts."""

    class FakeBar:
        def __init__(self, total: int | None, desc: str, unit: str, leave: bool) -> None:
            self.total = total
            self.desc = desc
            self.unit = unit
            self.leave = leave
            self.updates: list[int] = []
            self.closed = False

        def update(self, count: int) -> None:
            self.updates.append(count)

        def close(self) -> None:
            self.closed = True

    bars: list[FakeBar] = []

    def create_bar(*, total: int | None, desc: str, unit: str, leave: bool) -> FakeBar:
        bar = FakeBar(total, desc, unit, leave)
        bars.append(bar)
        return bar

    monkeypatch.setattr("paidiverpy.pipeline.progress.tqdm", create_bar)
    observer = ProgressObserver()
    observer(RunEvent(type="progress", phase="image_saving", completed=0, total=3, unit="images"))
    observer(RunEvent(type="progress", phase="image_saving", completed=2, total=3, unit="images"))
    observer(RunEvent(type="progress", phase="image_saving", completed=3, total=3, unit="images"))

    assert len(bars) == 1
    assert bars[0].desc == "Saving images"
    assert bars[0].updates == [2, 1]
    assert bars[0].closed


@pytest.mark.parametrize("consumer", ["callback", "observer", None])
def test_pipeline_compute_only_uses_dask_bar_without_event_consumer(monkeypatch: pytest.MonkeyPatch, consumer: str | None) -> None:
    """Structured progress consumers replace Dask's direct compute bar."""
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.use_dask = True
    pipeline.client = None
    pipeline.n_jobs = 2
    pipeline.event_callback = (lambda _event: None) if consumer == "callback" else None
    pipeline._progress_observer = Mock() if consumer == "observer" else None  # noqa: SLF001
    pipeline.images = Mock()
    pipeline.images.images = object()
    monkeypatch.setattr("paidiverpy.pipeline.pipeline.dask.compute", lambda _images: object())
    progress_bar = MagicMock()
    monkeypatch.setattr("paidiverpy.pipeline.pipeline.ProgressBar", progress_bar)

    pipeline._compute_images()  # noqa: SLF001

    assert progress_bar.called is (consumer is None)


@pytest.mark.parametrize("has_callback", [True, False])
def test_dask_open_only_uses_dask_bar_without_progress_callback(monkeypatch: pytest.MonkeyPatch, has_callback: bool) -> None:
    """Dask loading leaves rendering to an observer when one is configured."""
    layer = OpenLayer.__new__(OpenLayer)
    layer.use_dask = True
    layer.client = None
    layer.n_jobs = 2
    layer.progress_callback = (lambda _completed, _total, _elapsed: None) if has_callback else None
    layer.correct_input_path = Path()
    layer.step_metadata = {}
    layer.image_type = "JPG"
    layer.image_open_args = {}
    layer.storage_options = {}
    monkeypatch.setattr("paidiverpy.open_layer.open_layer.delayed", lambda _func: lambda **_kwargs: None)
    monkeypatch.setattr("paidiverpy.open_layer.open_layer.compute", lambda *_tasks: ((object(), object(), 1, 1),))
    progress_bar = MagicMock()
    monkeypatch.setattr("paidiverpy.open_layer.open_layer.ProgressBar", progress_bar)

    layer._process_images(pd.DataFrame({"filename": ["sample.jpg"]}))  # noqa: SLF001

    assert progress_bar.called is not has_callback


@pytest.mark.parametrize(("has_client", "has_callback"), [(False, False), (False, True), (True, False), (True, True)])
def test_dask_save_only_uses_dask_bar_without_progress_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    has_client: bool,
    has_callback: bool,
) -> None:
    """Image-saving callbacks replace Dask's direct thread and distributed bars."""
    layer = ImagesLayer()
    values = da.from_array(np.zeros(1, dtype=np.uint8), chunks=1)
    dataset = xr.Dataset(
        {
            "images": (("filename",), values),
            "original_height": (("filename",), [1]),
            "original_width": (("filename",), [1]),
            "filename": (("filename",), ["sample.png"]),
        }
    )
    layer.get_step = lambda _step, _last: dataset
    reported: list[int] = []
    layer.progress_callback = (lambda completed, _total, _elapsed: reported.append(completed)) if has_callback else None
    config = Mock()
    config.get_output_path.return_value = (tmp_path, False)
    tasks = MagicMock()
    tasks.data = values
    monkeypatch.setattr("paidiverpy.images_layer.xr.apply_ufunc", lambda *_args, **_kwargs: tasks)
    progress_bar = MagicMock()
    monkeypatch.setattr("paidiverpy.images_layer.ProgressBar", progress_bar)
    client = Mock() if has_client else None
    if has_callback and has_client:

        def as_completed_with_results(_futures: object, *, with_results: bool) -> list[tuple[None, np.ndarray]]:
            assert with_results
            return [(None, np.array([1]))]

        monkeypatch.setattr("paidiverpy.images_layer.as_completed", as_completed_with_results)

    layer.save(config=config, client=client, n_jobs=2, use_dask=True)

    assert progress_bar.called is not has_callback
    if has_callback:
        assert reported == ([0, 1] if has_client else [0])
