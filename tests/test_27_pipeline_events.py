"""Unit tests for the pipeline execution event contract."""

import pytest
from paidiverpy.pipeline.events import RunEvent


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
