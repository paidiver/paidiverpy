"""Unit tests for the pipeline execution event contract."""

import json
import logging
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock
from unittest.mock import Mock
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask import delayed
from paidiverpy import Paidiverpy
from paidiverpy.dashboard.runner import emit
from paidiverpy.images_layer import ImagesLayer
from paidiverpy.open_layer.open_layer import OpenLayer
from paidiverpy.pipeline.events import ProgressPhase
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


def test_phase_lifecycle_event_validates_phase_and_failure_message() -> None:
    """Phase lifecycle events require a meaningful phase and failure detail."""
    with pytest.raises(ValueError, match="requires phase='image_loading'"):
        RunEvent(type="image_loading_started")

    with pytest.raises(ValueError, match="requires phase='image_saving'"):
        RunEvent(type="save_failed", phase="image_loading", message="disk full")

    with pytest.raises(ValueError, match="requires an error message"):
        RunEvent(type="save_failed", phase="image_saving")

    with pytest.raises(ValueError, match="requires an error message"):
        RunEvent(type="comparison_failed", phase="parameter_comparison")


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

        def refresh(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    bars: list[FakeBar] = []
    messages: list[str] = []

    def create_bar(
        *,
        total: int | None,
        desc: str,
        unit: str = "",
        leave: bool,
        bar_format: str | None = None,
    ) -> FakeBar:
        del bar_format
        bar = FakeBar(total, desc, unit, leave)
        bars.append(bar)
        return bar

    create_bar.write = messages.append
    monkeypatch.setattr("paidiverpy.pipeline.progress.tqdm", create_bar)
    observer = ProgressObserver()
    observer(RunEvent(type="save_started", phase="image_saving"))
    observer(RunEvent(type="progress", phase="image_saving", completed=0, total=3, unit="images"))
    observer(RunEvent(type="progress", phase="image_saving", completed=2, total=3, unit="images"))
    observer(RunEvent(type="progress", phase="image_saving", completed=3, total=3, unit="images"))
    observer(RunEvent(type="save_completed", phase="image_saving", duration_seconds=1.25))

    assert len(bars) == 1
    assert bars[0].desc == "Saving images"
    assert bars[0].updates == [2, 1]
    assert bars[0].closed
    assert messages == ["Completed saving images in 1.2s"]


def test_progress_observer_keeps_step_feedback_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step start and completion remain visible after transient bars close."""
    messages: list[str] = []
    monkeypatch.setattr("paidiverpy.pipeline.progress.tqdm.write", messages.append)
    observer = ProgressObserver()

    observer(RunEvent(type="step_started", step_index=1, step_name="resize"))
    observer(RunEvent(type="step_completed", step_index=1, step_name="resize", duration_seconds=1.25))

    assert messages == ["Running step 2: resize", "Completed step: resize in 1.2s"]


@pytest.mark.parametrize(
    ("event_type", "phase"),
    [
        ("image_loading_failed", "image_loading"),
        ("compute_failed", "image_computation"),
        ("save_failed", "image_saving"),
    ],
)
def test_progress_observer_closes_on_phase_failure(
    monkeypatch: pytest.MonkeyPatch,
    event_type: str,
    phase: ProgressPhase,
) -> None:
    """Terminal progress bars stop when any reported phase fails."""

    class FakeBar:
        def __init__(self, **_kwargs: object) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    bars: list[FakeBar] = []

    def create_bar(**kwargs: object) -> FakeBar:
        bar = FakeBar(**kwargs)
        bars.append(bar)
        return bar

    create_bar.write = lambda _message: None
    monkeypatch.setattr("paidiverpy.pipeline.progress.tqdm", create_bar)
    observer = ProgressObserver()
    start_type = {
        "image_loading_failed": "image_loading_started",
        "compute_failed": "compute_started",
        "save_failed": "save_started",
    }[event_type]
    observer(RunEvent(type=start_type, phase=phase))
    observer(RunEvent(type=event_type, phase=phase, message="phase failed"))

    assert len(bars) == 1
    assert bars[0].closed


@pytest.mark.parametrize("fail", [False, True])
def test_pipeline_save_images_emits_lifecycle_events_and_restores_callback(
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    """Direct saves report start/completion or failure and restore layer callbacks."""
    pipeline = Pipeline.__new__(Pipeline)
    events: list[RunEvent] = []
    pipeline.event_callback = events.append
    pipeline._progress_observer = None  # noqa: SLF001
    pipeline.images = Mock()
    pipeline.config = Mock()
    pipeline.config.general.output_path = "output"
    original_callback = object()
    pipeline.images.progress_callback = original_callback

    def save(_paidiverpy: Paidiverpy, **_kwargs: object) -> None:
        assert pipeline.images.progress_callback == pipeline._emit_image_saving_progress  # noqa: SLF001
        if fail:
            error = "disk full"
            raise RuntimeError(error)

    monkeypatch.setattr(Paidiverpy, "save_images", save)

    if fail:
        with pytest.raises(RuntimeError, match="disk full"):
            pipeline.save_images()
    else:
        pipeline.save_images()

    assert [event.type for event in events] == ["save_started", "save_failed" if fail else "save_completed"]
    assert all(event.phase == "image_saving" for event in events)
    if fail:
        assert events[-1].message == "disk full"
    else:
        assert events[-1].message == "Saved to output"
    assert pipeline.images.progress_callback is original_callback


@pytest.mark.parametrize("fail", [False, True])
def test_pipeline_reports_loading_lifecycle_and_step_failure(fail: bool) -> None:
    """Raw image loading has explicit phase boundaries and preserves step errors."""

    class FakeOpenLayer(OpenLayer):
        def __init__(self, **_kwargs: object) -> None:
            self.progress_callback = None
            self.images = Mock()
            self.metadata = Mock()
            self.test = False

        def run(self) -> None:
            if fail:
                error = "image read failed"
                raise RuntimeError(error)

    pipeline = Pipeline.__new__(Pipeline)
    pipeline.steps = [("raw", FakeOpenLayer, {})]
    pipeline.runned_steps = -1
    events: list[RunEvent] = []
    pipeline.event_callback = events.append
    pipeline._progress_observer = None  # noqa: SLF001
    pipeline.logger = logging.getLogger("test-pipeline-events")
    pipeline.config = Mock()
    pipeline.config.general.input_path = Path("images")
    pipeline.set_metadata = Mock()
    pipeline._get_step_name = lambda step_class: step_class.__name__  # noqa: SLF001

    if fail:
        with pytest.raises(RuntimeError, match="image read failed"):
            pipeline._run_steps()  # noqa: SLF001
        assert [event.type for event in events][-2:] == ["image_loading_failed", "step_failed"]
        assert events[-2].phase == "image_loading"
        assert events[-2].message == "image read failed"
        assert events[-1].step_name == "raw"
    else:
        pipeline._run_steps()  # noqa: SLF001
        assert [event.type for event in events] == [
            "step_started",
            "image_loading_started",
            "image_loading_completed",
            "step_completed",
        ]
        assert events[1].phase == events[2].phase == "image_loading"


@pytest.mark.parametrize("use_dask", [False, True])
def test_image_saving_progress_is_monotonic_and_finishes_at_total(tmp_path: Path, use_dask: bool) -> None:
    """Sequential and threaded saves report monotonic counts ending at total."""
    filenames = ("first", "second")
    total_images = len(filenames)
    image_values = np.zeros((total_images, 1, 1, 3), dtype=np.uint8)
    image_data = da.from_array(image_values, chunks=(1, 1, 1, 3)) if use_dask else image_values
    layer = ImagesLayer()
    dataset = xr.Dataset(
        {
            "images": (("filename", "y", "x", "band"), image_data),
            "original_height": (("filename",), [1] * total_images),
            "original_width": (("filename",), [1] * total_images),
            "filename": (("filename",), np.array(filenames)),
        }
    )

    def get_step(step: str | int | None = None, last: bool = False, flag: int | None = None) -> xr.Dataset:
        del step, last, flag
        return dataset

    layer.get_step = get_step
    progress: list[tuple[int, int]] = []
    layer.progress_callback = lambda completed, total, _elapsed: progress.append((completed, total))
    config = Mock()
    config.get_output_path.return_value = (tmp_path, False)

    layer.save(config=config, use_dask=use_dask, n_jobs=2)

    completed = [count for count, _ in progress]
    assert completed == sorted(completed)
    assert completed[0] == 0
    assert completed[-1] == total_images
    assert all(total == total_images and count <= total for count, total in progress)
    assert (tmp_path / "first.png").is_file()
    assert (tmp_path / "second.png").is_file()


def test_pipeline_loading_progress_is_monotonic_and_completes() -> None:
    """Sequential pipeline loading reaches its image total before phase completion."""
    events: list[RunEvent] = []
    pipeline = Pipeline(config_file_path="tests/config_files/config_benthic.yml", event_callback=events.append)

    pipeline.run()

    progress = [event for event in events if event.type == "progress" and event.phase == "image_loading"]
    counts = [event.completed for event in progress if event.completed is not None]
    total = progress[-1].total
    assert total is not None
    assert counts == sorted(counts)
    assert counts[0] == 0
    assert counts[-1] == total
    assert all(event.total == total for event in progress)
    event_types = [event.type for event in events]
    assert event_types.index("image_loading_started") < event_types.index("image_loading_completed")


def test_pipeline_compute_with_progress_preserves_image_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Structured progress consumers do not alter Dask materialized values."""

    def materialize(event_callback: Callable[[RunEvent], None] | None) -> np.ndarray:
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.use_dask = True
        pipeline.client = None
        pipeline.n_jobs = 2
        pipeline.event_callback = event_callback
        pipeline._progress_observer = None  # noqa: SLF001
        images = Mock()
        pipeline.images = images
        images.images = da.arange(6, chunks="auto")

        def set_images(result: tuple[np.ndarray, ...]) -> None:
            images.images = result[0]

        images.set_images.side_effect = set_images
        pipeline._compute_images()  # noqa: SLF001
        return np.asarray(images.images)

    def create_progress_bar() -> MagicMock:
        return MagicMock()

    monkeypatch.setattr("paidiverpy.pipeline.pipeline.ProgressBar", create_progress_bar)

    without_progress = materialize(None)

    def ignore_event(_event: RunEvent) -> None:
        return None

    with_progress = materialize(ignore_event)

    np.testing.assert_array_equal(with_progress, without_progress)


def test_local_dask_compute_emits_monotonic_task_progress() -> None:
    """Local Dask computation reports real task completion through the event contract."""
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.use_dask = True
    pipeline.client = None
    pipeline.n_jobs = 2
    events: list[RunEvent] = []
    pipeline.event_callback = events.append
    pipeline._progress_observer = None  # noqa: SLF001
    pipeline.images = Mock()
    pipeline.images.images = da.arange(20, chunks=2)
    pipeline.images.set_images.side_effect = lambda result: setattr(pipeline.images, "images", result[0])

    pipeline._compute_images()  # noqa: SLF001

    progress = [event for event in events if event.type == "progress"]
    counts = [event.completed for event in progress]
    assert counts == sorted(counts)
    assert counts[0] == 0
    assert counts[-1] == progress[-1].total
    assert all(event.phase == "image_computation" and event.unit == "tasks" for event in progress)


def test_distributed_dask_compute_and_loading_emit_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distributed futures report computation and image-loading completion."""
    futures = [Mock(key=f"chunk-{index}") for index in range(3)]
    client = Mock()
    persisted = object()
    materialized = object()
    client.persist.return_value = persisted
    client.compute.return_value = Mock()
    client.gather.return_value = materialized
    monkeypatch.setattr("paidiverpy.pipeline.pipeline.futures_of", lambda _persisted: futures)
    monkeypatch.setattr("paidiverpy.pipeline.pipeline.as_completed", lambda _futures: iter(futures))

    pipeline = Pipeline.__new__(Pipeline)
    pipeline.use_dask = True
    pipeline.client = client
    events: list[RunEvent] = []
    pipeline.event_callback = events.append
    pipeline._progress_observer = None  # noqa: SLF001
    pipeline.images = Mock()
    pipeline.images.images = object()
    pipeline._can_safely_persist = lambda _collection: True  # noqa: SLF001

    pipeline._compute_images()  # noqa: SLF001

    compute_progress = [event for event in events if event.phase == "image_computation"]
    assert [event.completed for event in compute_progress] == [0, 1, 2, 3]
    assert pipeline.images.set_images.call_args.args == (materialized,)
    client.cancel.assert_called_once_with(persisted)

    layer = OpenLayer.__new__(OpenLayer)
    layer.client = client
    loading: list[tuple[int, int]] = []
    layer.progress_callback = lambda completed, total, _elapsed: loading.append((completed, total))
    client.compute.return_value = futures

    def completed_with_results(_futures: object, *, with_results: bool) -> object:
        assert with_results
        return iter(zip(futures, [0, 1, 2], strict=True))

    monkeypatch.setattr(
        "paidiverpy.open_layer.open_layer.as_completed",
        completed_with_results,
    )
    results = layer._compute_delayed_images([delayed(lambda value: value)(value) for value in range(3)])  # noqa: SLF001

    assert results == [0, 1, 2]
    assert loading == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_distributed_compute_falls_back_when_persist_is_unsafe() -> None:
    """Unsafe persistence estimates retain the original memory-safe compute path."""
    client = Mock()
    future = Mock()
    materialized = object()
    client.compute.return_value = future
    client.gather.return_value = materialized
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.use_dask = True
    pipeline.client = client
    pipeline.event_callback = Mock()
    pipeline._progress_observer = None  # noqa: SLF001
    pipeline.logger = Mock()
    pipeline.images = Mock()
    collection = object()
    pipeline.images.images = collection
    pipeline._can_safely_persist = lambda _collection: False  # noqa: SLF001

    pipeline._compute_images()  # noqa: SLF001

    client.persist.assert_not_called()
    client.compute.assert_called_once_with(collection)
    client.gather.assert_called_once_with(future)
    pipeline.images.set_images.assert_called_once_with(materialized)


def test_distributed_persist_is_released_after_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Temporary persisted chunks are cancelled when final materialization fails."""
    persisted = object()
    future = Mock()
    client = Mock()
    client.persist.return_value = persisted
    client.compute.return_value = future
    client.gather.side_effect = RuntimeError("worker failed")
    monkeypatch.setattr("paidiverpy.pipeline.pipeline.futures_of", lambda _persisted: [])
    monkeypatch.setattr("paidiverpy.pipeline.pipeline.as_completed", lambda _futures: iter(()))
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.client = client
    pipeline.event_callback = Mock()
    pipeline._progress_observer = None  # noqa: SLF001

    with pytest.raises(RuntimeError, match="worker failed"):
        pipeline._compute_distributed_with_progress(object())  # noqa: SLF001

    client.cancel.assert_called_once_with(persisted)


def test_persist_safety_uses_worker_and_driver_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    """Automatic persistence requires conservative worker and driver memory headroom."""
    gib = 1024**3
    client = Mock()
    client.scheduler_info.return_value = {
        "workers": {
            "worker": {
                "memory_limit": 2 * gib,
                "metrics": {"memory": gib // 2},
            }
        }
    }
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.client = client
    pipeline.event_callback = Mock()
    pipeline._progress_observer = None  # noqa: SLF001
    collection = Mock(nbytes=100 * 1024**2)
    monkeypatch.setattr("paidiverpy.pipeline.pipeline.psutil.virtual_memory", lambda: Mock(available=4 * gib))

    assert pipeline._can_safely_persist(collection)  # noqa: SLF001

    client.scheduler_info.return_value["workers"]["worker"]["metrics"]["memory"] = int(1.3 * gib)
    assert not pipeline._can_safely_persist(collection)  # noqa: SLF001


def test_dashboard_runner_forwards_phase_events_as_json_lines(capsys: pytest.CaptureFixture[str]) -> None:
    """Dashboard event transport keeps lifecycle payloads valid JSON lines."""
    event = RunEvent(type="save_failed", phase="image_saving", message="disk full")

    emit("run_event", **event.to_dict())

    assert json.loads(capsys.readouterr().out) == {
        "event": "run_event",
        "type": "save_failed",
        "phase": "image_saving",
        "message": "disk full",
    }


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
