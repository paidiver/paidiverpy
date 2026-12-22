"""Pipeline builder class for image preprocessing."""

import gc
import logging
from collections.abc import Callable
from importlib.resources import files
from operator import index as integer_index
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from typing import Any
import dask
from paidiverpy.utils.report import export_pipeline_report

try:
    import psutil
except ImportError:  # pragma: no cover - optional outside GUI installations
    psutil = None
from dask.diagnostics import ProgressBar
from dask.distributed import as_completed
from distributed.client import futures_of
from jsonschema import ValidationError
from paidiverpy import Paidiverpy
from paidiverpy.config.config_params import ConfigParams
from paidiverpy.config.configuration import Configuration
from paidiverpy.custom_layer.custom_layer import CustomLayer
from paidiverpy.metadata_parser import MetadataParser
from paidiverpy.models.parameter_comparison import ParameterComparisonConfig
from paidiverpy.open_layer import OpenLayer
from paidiverpy.pipeline.events import RunEvent
from paidiverpy.pipeline.pipeline_params import STEPS_CLASS_TYPES
from paidiverpy.pipeline.progress import ProgressObserver
from paidiverpy.utils import formating_html
from paidiverpy.utils.dask_progress import DaskProgressCallback
from paidiverpy.utils.docker import is_running_in_docker
from paidiverpy.utils.exceptions import raise_value_error
from paidiverpy.utils.install_packages import _normalise_dependencies
from paidiverpy.utils.install_packages import check_and_install_dependencies
from paidiverpy.utils.logging_functions import VerboseLevel
from paidiverpy.utils.parallellisation import parse_parallellisation_params

if TYPE_CHECKING:
    from src.paidiverpy.pipeline.parameter_comparison.parameter_comparison import ParameterComparisonResult

STEP_WITHOUT_PARAMS = 2
STEP_WITH_PARAMS = 3
ETA_MIN_COMPLETED_TASKS = 5
PERSIST_PEAK_MEMORY_FACTOR = 2.5
PERSIST_HEADROOM_FRACTION = 0.5
PERSIST_MAX_WORKER_RSS_FRACTION = 0.6
PERSIST_MAX_DRIVER_MEMORY_FRACTION = 0.5


class Pipeline(Paidiverpy):
    """Pipeline builder class for image preprocessing.

    Args:
        config_params (dict | ConfigParams, optional): The configuration parameters.
            It can contain the following keys / attributes:
            - input_path (str): The path to the input files.
            - output_path (str): The path to the output files.
            - metadata_path (str): The path to the metadata file.
            - metadata_type (str): The type of the metadata file.
            - track_changes (bool): Whether to track changes.
            - n_jobs (int): The number of n_jobs.
        config_file_path (str): The path to the configuration file.
        config (Configuration): The configuration object.
        metadata (MetadataParser): The metadata object.
        steps (list[tuple], optional): The steps of the pipeline.
        track_changes (bool): Whether to track changes. Defaults to None, which means
            it will be set to the value of the configuration file.
        event_callback (Callable[[RunEvent], None] | None): Optional event observer. When omitted,
            progress is displayed in the terminal or notebook at info verbosity.
        logger (logging.Logger): The logger object.
        raise_error (bool): Whether to raise an error.
        verbose (int): verbose level (0 = none, 1 = errors/warnings, 2 = info).
    """

    def __init__(
        self,
        config_params: dict[str, Any] | ConfigParams | None = None,
        config_file_path: str | None = None,
        config: Configuration | None = None,
        metadata: MetadataParser | None = None,
        steps: list[tuple[str, type, dict[str, Any]]] | None = None,
        track_changes: bool | None = None,
        event_callback: Callable[[RunEvent], None] | None = None,
        logger: logging.Logger | None = None,
        raise_error: bool = False,
        verbose: int = 2,
    ):
        super().__init__(
            config_params=config_params,
            config_file_path=config_file_path,
            metadata=metadata,
            config=config,
            track_changes=track_changes,
            logger=logger,
            raise_error=raise_error,
            verbose=verbose,
        )
        self.event_callback = event_callback
        self.progress_observer = ProgressObserver() if event_callback is None and self.verbose >= VerboseLevel.INFO else None
        self.client = parse_parallellisation_params(self.config.general)
        if steps is None:
            steps = self._convert_config_to_steps()
        else:
            for step in steps:
                step_name = self.get_step_name(step[1])
                name = step[0]
                step[2]["name"] = name
                step[2]["step_name"] = step_name
                if name == "raw":
                    self.config.add_general(step[2])
                else:
                    self.config.add_step(parameters=step[2], step_class=step[1])
        self.steps = steps
        self.runned_steps = -1

    def run(self, from_step: int | None = None, close_client: bool = True, save_images: bool = False) -> None:
        """Run the pipeline.

        Args:
            from_step (int, optional): The step to start from. Defaults to None,
                which means the pipeline will start from the last runned step.
            close_client (bool, optional): Whether to close the client. Defaults to True.
            save_images (bool, optional): Whether to save the images after running the pipeline. Defaults to False.

        Raises:
            ValueError: No steps defined for the pipeline
            ValueError: Invalid step format
        """
        started = perf_counter()
        self.emit_event(RunEvent(type="pipeline_started"))
        try:
            self._validate_pipeline()
            self._validate_from_step(from_step)
            self._prepare_custom_dependencies()
            self._log_client_info()

            self._run_steps()
            compute_started = perf_counter()
            self.emit_event(RunEvent(type="compute_started", phase="image_computation", message="Materializing image data"))
            try:
                self._compute_images()
            except Exception as exc:
                self.emit_event(
                    RunEvent(
                        type="compute_failed",
                        phase="image_computation",
                        duration_seconds=perf_counter() - compute_started,
                        message=str(exc) or type(exc).__name__,
                    )
                )
                raise
            self.emit_event(
                RunEvent(
                    type="compute_completed",
                    phase="image_computation",
                    duration_seconds=perf_counter() - compute_started,
                )
            )
            if save_images:
                self.save_images()
        except Exception as exc:
            self.emit_event(RunEvent(type="pipeline_failed", duration_seconds=perf_counter() - started, message=str(exc)))
            raise
        finally:
            if self.client is not None and close_client:
                self.client.close()
        self.emit_event(RunEvent(type="pipeline_completed", duration_seconds=perf_counter() - started))

    def save_images(
        self,
        step: str | int | None = None,
        image_format: str = "png",
        output_path: str | Path | None = None,
    ) -> None:
        """Save images and emit progress for completed image writes."""
        previous_callback = self.images.progress_callback
        resolved_output_path = output_path or self.config.general.output_path
        save_started = perf_counter()
        self.emit_event(RunEvent(type="save_started", phase="image_saving"))
        try:
            if self.event_callback is not None or self.progress_observer is not None:
                self.images.progress_callback = self._emit_image_saving_progress
            super().save_images(step=step, image_format=image_format, output_path=output_path)
        except Exception as exc:
            self.emit_event(
                RunEvent(
                    type="save_failed",
                    phase="image_saving",
                    duration_seconds=perf_counter() - save_started,
                    message=str(exc) or type(exc).__name__,
                )
            )
            raise
        else:
            self.emit_event(
                RunEvent(
                    type="save_completed",
                    phase="image_saving",
                    duration_seconds=perf_counter() - save_started,
                    message=f"Saved to {resolved_output_path}",
                )
            )
        finally:
            self.images.progress_callback = previous_callback
            if self.progress_observer is not None:
                self.progress_observer.close()

    def compare_parameters(
        self,
        comparison: str | ParameterComparisonConfig,
    ) -> "ParameterComparisonResult":
        """Run a configured parameter comparison without modifying this pipeline.

        Args:
            comparison: A comparison name from the configuration or an explicit definition.

        Returns:
            Structured results for every compared step and parameter combination.
        """
        from src.paidiverpy.pipeline.parameter_comparison.parameter_comparison import ParameterComparison  # noqa: PLC0415

        if isinstance(comparison, str):
            matches = [item for item in self.config.parameter_comparisons if item.name == comparison]
            if not matches:
                msg = f"Parameter comparison '{comparison}' is not defined"
                raise ValueError(msg)
            comparison_config = matches[0]
        else:
            comparison_config = comparison
        return ParameterComparison(self, comparison_config).run()

    def _run_steps(self) -> None:
        """Run the configured processing steps."""
        for index, step in enumerate(self.steps):
            if index <= self.runned_steps:
                continue

            step_name, step_class, step_params = self.get_steps_params(step)
            step_started = perf_counter()
            step_type = self.get_step_name(step_class)
            self.emit_event(
                RunEvent(
                    type="step_started",
                    step_index=index,
                    step_name=step_name,
                    step_type=step_type,
                )
            )
            self.logger.debug(
                "Running step %s: %s - %s",
                index,
                step_name,
                step_class.__name__,
            )
            step_params["step_name"] = self.get_step_name(step_class)
            step_params["name"] = step_name
            loading_started: float | None = None
            try:
                if step_name == "raw":
                    step_instance = step_class(
                        paidiverpy=self,
                        step_name=step_name,
                        parameters=step_params,
                    )
                    if isinstance(step_instance, OpenLayer) and (self.event_callback is not None or self.progress_observer is not None):
                        step_instance.progress_callback = self._emit_image_loading_progress
                    self.set_metadata(dataset_metadata={"input_path": str(self.config.general.input_path)})
                elif step_class.__name__ == "CustomLayer":
                    step_instance = self.process_custom_algorithm(step_params, index - 1)
                else:
                    step_instance = step_class(
                        paidiverpy=self,
                        step_name=step_name,
                        parameters=step_params,
                        config_index=index - 1,
                    )
                loading_started = self._start_image_loading(step_instance)
                step_instance.run()
                self._finish_image_loading(loading_started)
            except Exception as exc:
                self._finish_image_loading(loading_started, error=exc)
                self.emit_event(
                    RunEvent(
                        type="step_failed",
                        step_index=index,
                        step_name=step_name,
                        step_type=step_type,
                        duration_seconds=perf_counter() - step_started,
                        message=str(exc),
                    )
                )
                raise
            test = getattr(step_instance, "test", False)
            if not test:
                self.images = step_instance.images
                self.metadata = step_instance.metadata
                self.runned_steps = index
            self.logger.debug("Step %s completed", index)
            self.emit_event(
                RunEvent(
                    type="step_completed",
                    step_index=index,
                    step_name=step_name,
                    step_type=step_type,
                    duration_seconds=perf_counter() - step_started,
                )
            )

            del step_instance
            gc.collect()

    def _start_image_loading(self, step_instance: object) -> float | None:
        """Emit the start of raw loading and return its timing origin.

        Args:
            step_instance (object): The instance of the step.

        Returns:
            float | None: The timing origin of the loading, if it was started.
        """
        if not isinstance(step_instance, OpenLayer):
            return None
        started = perf_counter()
        self.emit_event(RunEvent(type="image_loading_started", phase="image_loading"))
        return started

    def _finish_image_loading(self, started: float | None, error: Exception | None = None) -> None:
        """Emit image-loading completion or failure when the step is a loader.

        Args:
            started (float | None): The timing origin of the loading, if it was started.
            error (Exception | None): The error that occurred, if any.
        """
        if started is None:
            return
        if error is None:
            event = RunEvent(
                type="image_loading_completed",
                phase="image_loading",
                duration_seconds=perf_counter() - started,
            )
        else:
            event = RunEvent(
                type="image_loading_failed",
                phase="image_loading",
                duration_seconds=perf_counter() - started,
                message=str(error) or type(error).__name__,
            )
        self.emit_event(event)

    def emit_event(self, event: RunEvent) -> None:
        """Notify an optional observer without coupling core execution to a UI.

        Args:
            event (RunEvent): The event to emit.
        """
        callback = self.event_callback
        if callback is None:
            callback = self.progress_observer
        if callback is not None:
            try:
                callback(event)
            except Exception:
                self.logger.exception("Pipeline event callback failed for event '%s'", event.type)

    def _emit_image_loading_progress(self, completed: int, total: int, elapsed_seconds: float) -> None:
        """Create an image-loading progress event from the raw loader's counters.

        Args:
            completed (int): The number of images loaded so far.
            total (int): The total number of images to load.
            elapsed_seconds (float): The elapsed time in seconds since the loading started.
        """
        self.emit_event(
            RunEvent(
                type="progress",
                phase="image_loading",
                completed=completed,
                total=total,
                unit="images",
                elapsed_seconds=elapsed_seconds,
            )
        )

    def _emit_image_saving_progress(self, completed: int, total: int, elapsed_seconds: float) -> None:
        """Create an image-saving progress event from completed image writes.

        Args:
            completed (int): The number of images saved so far.
            total (int): The total number of images to save.
            elapsed_seconds (float): The elapsed time in seconds since the saving started.
        """
        self.emit_event(
            RunEvent(
                type="progress",
                phase="image_saving",
                completed=completed,
                total=total,
                unit="images",
                elapsed_seconds=elapsed_seconds,
            )
        )

    def _emit_image_computation_progress(self, completed: int, total: int, elapsed_seconds: float) -> None:
        """Create a task-level computation progress event."""
        remaining = None
        if completed >= ETA_MIN_COMPLETED_TASKS and completed < total and elapsed_seconds > 0:
            remaining = (total - completed) * elapsed_seconds / completed
        self.emit_event(
            RunEvent(
                type="progress",
                phase="image_computation",
                completed=completed,
                total=total,
                unit="tasks",
                elapsed_seconds=elapsed_seconds,
                estimated_remaining_seconds=remaining,
            )
        )

    def _compute_images(self) -> None:
        """Materialize any dask-backed images after the step pipeline finishes."""
        if self.use_dask:
            if self.client is not None:
                if self._can_safely_persist(self.images.images):
                    dataset = self._compute_distributed_with_progress(self.images.images)
                else:
                    self.logger.info("Using memory-safe distributed computation without task-level progress")
                    dataset = self.client.gather(self.client.compute(self.images.images))
                self.images.set_images(dataset)
            else:
                if self.event_callback is not None or self.progress_observer is not None:
                    progress = DaskProgressCallback(self._emit_image_computation_progress)
                else:
                    progress = ProgressBar()
                with dask.config.set(scheduler="threads", num_workers=self.n_jobs), progress:
                    self.images.set_images(dask.compute(self.images.images))
        if isinstance(self.images.images, tuple):
            self.images.set_images(self.images.images[0])

    def _compute_distributed_with_progress(self, collection: object) -> object:
        """Persist a collection temporarily and report completed distributed chunks."""
        persisted = None
        try:
            started = perf_counter()
            persisted = self.client.persist(collection)
            futures = futures_of(persisted)
            total = len(futures)
            self._emit_image_computation_progress(0, total, 0.0)
            interval = max(1, (total + 99) // 100)
            for completed, _future in enumerate(as_completed(futures), start=1):
                if completed == 1 or completed % interval == 0 or completed == total:
                    self._emit_image_computation_progress(completed, total, perf_counter() - started)
            return self.client.gather(self.client.compute(persisted))
        finally:
            if persisted is not None:
                self.client.cancel(persisted)

    def _can_safely_persist(self, collection: object) -> bool:
        """Return whether worker and driver memory have conservative persistence headroom."""
        if self.event_callback is None and self.progress_observer is None:
            return False
        output_bytes = self._estimate_collection_bytes(collection)
        if output_bytes is None or psutil is None:
            return False
        try:
            workers = list(self.client.scheduler_info()["workers"].values())
            driver_available = psutil.virtual_memory().available
        except (KeyError, TypeError, OSError):
            return False
        if not workers:
            return False

        total_headroom = 0
        for worker in workers:
            memory_limit = int(worker.get("memory_limit", 0))
            rss = int(worker.get("metrics", {}).get("memory", 0))
            if memory_limit <= 0 or rss >= memory_limit * PERSIST_MAX_WORKER_RSS_FRACTION:
                return False
            total_headroom += max(0, memory_limit - rss)

        estimated_peak = output_bytes * PERSIST_PEAK_MEMORY_FACTOR
        return estimated_peak <= total_headroom * PERSIST_HEADROOM_FRACTION and output_bytes <= driver_available * PERSIST_MAX_DRIVER_MEMORY_FRACTION

    @staticmethod
    def _estimate_collection_bytes(collection: object) -> int | None:
        """Estimate the materialized uncompressed size of a Dask or Xarray collection."""
        nbytes = getattr(collection, "nbytes", None)
        try:
            estimated_bytes = integer_index(nbytes)
        except TypeError:
            estimated_bytes = None
        if estimated_bytes is not None and estimated_bytes >= 0:
            return estimated_bytes
        data_vars = getattr(collection, "data_vars", None)
        if data_vars is None:
            return None
        try:
            return sum(int(variable.size) * int(variable.dtype.itemsize) for variable in data_vars.values())
        except (AttributeError, TypeError, ValueError):
            return None

    def process_custom_algorithm(self, step_params: dict[str, Any], config_index: int) -> CustomLayer:
        """Process a custom algorithm.

        Args:
            step_params (dict): The parameters of the custom algorithm.
            config_index (int): The index of the configuration.

        Raises:
            ValueError: If the file path is not provided.
            ValueError: If the file does not exist.
            ValueError: If the custom algorithm does not have a 'run' method.

        Returns:
            CustomLayer: An instance of the custom algorithm class.
        """
        class_name = step_params.get("class_name")
        algorithm_name = step_params.get("name")
        file_path = step_params.get("file_path", "")
        if not file_path:
            msg = f"File path not provided for custom algorithm {algorithm_name}"
            self.logger.error(msg)
            raise ValueError(msg)
        is_docker = is_running_in_docker()
        if is_docker:
            file_name = file_path.split("/")[-1]
            file_path = "/app/custom_algorithms/" + file_name
        if step_params.get("file_path") == "example":
            file_path = files("paidiverpy").joinpath("custom_layer/_custom_algorithm_example.py")
        elif step_params.get("file_path") == "example_dataset":
            file_path = files("paidiverpy").joinpath("custom_layer/_custom_algorithm_example_dataset.py")
        try:
            step_class = self.load_custom_algorithm(file_path, class_name, algorithm_name)
        except FileNotFoundError as e:
            msg = f"File {file_path} not found for custom algorithm {algorithm_name}"
            self.logger.error(msg)
            raise FileNotFoundError(msg) from e
        except AttributeError as e:
            msg = f"Class {class_name} not found in file {file_path} for custom algorithm {algorithm_name}"
            self.logger.error(msg)
            raise AttributeError(msg) from e
        custom_layer = step_class(
            paidiverpy=self,
            step_name=algorithm_name,
            parameters=step_params,
            config_index=config_index,
        )
        custom_layer.set_dependencies_prepared(True)
        return custom_layer

    def _validate_pipeline(self) -> None:
        """Validate the pipeline.

        Raises:
            ValueError: No steps defined for the pipeline
        """
        if not self.steps:
            self.logger.error("No steps defined for the pipeline")
            msg = "No steps defined for the pipeline"
            raise ValueError(msg)

    def _validate_from_step(self, from_step: int | None) -> None:
        """Validate the from_step parameter.

        Args:
            from_step (int | None): The step to start from.
        """
        if from_step is not None:
            if not self.images.images:
                msg = "You cannot run the pipeline from a specific step if no step has been run"
                self.logger.error(msg)
                raise_value_error(msg)
            if len(self.images.images) > from_step:
                self.runned_steps = from_step
                self.metadata.metadata.loc[self.metadata.metadata["flag"] > from_step + 1, "flag"] = 0
                self.images.remove_steps_by_order(from_step + 1)
            else:
                self.logger.warning(
                    "Step %s does not exist. Run the pipeline from the beginning",
                    from_step,
                )

    def _log_client_info(self) -> None:
        """Log information about the Dask client or number of jobs."""
        if not self.client:
            self.logger.info("Processing images using %s cores", self.n_jobs)
        else:
            self.logger.info(
                "Processing images using Dask client at: %s",
                self.client.dashboard_link,
            )

    def _prepare_custom_dependencies(self) -> None:
        """Install all custom-algorithm dependencies before running pipeline steps."""
        dependencies: list[str] = []
        dependencies_paths: list[str] = []
        for index, step in enumerate(self.steps):
            if index <= self.runned_steps:
                continue
            _, step_class, step_params = self.get_steps_params(step)
            if step_class.__name__ == "CustomLayer":
                dependencies.extend(_normalise_dependencies(step_params.get("dependencies")))
                dependencies_path = step_params.get("dependencies_path")
                if dependencies_path:
                    dependencies_paths.append(dependencies_path)
        check_and_install_dependencies(dependencies, dependencies_paths)

    def get_steps_params(self, step: tuple[str, type, dict[str, Any]] | tuple[str, type]) -> tuple[str, type, dict[str, Any]]:
        """Get the parameters of the step.

        Args:
            step (tuple): The step.
        """
        if len(step) == STEP_WITHOUT_PARAMS:
            step_name, step_class = step
            step_params = {}
        else:
            step_name, step_class, step_params = step
        return step_name, step_class, step_params

    def export_config(self, output_path: str | None = None) -> str | None:
        """Export the configuration to a yaml file.

        Args:
            output_path (str, optional): The path to save the configuration file.

        Returns:
            None | str: The config file as string if output_path is None,
                otherwise None.
        """
        return self.config.export(output_path)

    def export_report(self, output_path: str | Path = "pipeline_report.html", max_images: int = 12) -> None:
        """Export an HTML report containing the pipeline configuration and available results.

        Args:
            output_path: HTML file to create.
            max_images: Maximum number of preview images shown for each retained step.
        """
        export_pipeline_report(self, output_path, max_images=max_images)

    def add_step(
        self,
        step_name: str,
        step_class: type,
        parameters: dict[str, Any],
        index: int | None = None,
        substitute: bool = False,
    ) -> None:
        """Add a step to the pipeline.

        Args:
            step_name (str): Name of the step.
            step_class (str | type): Class of the step.
            parameters (dict): Parameters for the step.
            index (int, optional): Index of the step. It is only used when you
                want to add a step in a specific position. Defaults to None.
            substitute (bool, optional): Whether to substitute the step in the
                specified index. Defaults to False.
        """
        if not parameters.get("name"):
            parameters["name"] = step_name
        parameters["step_name"] = self.get_step_name(step_class)
        parameters["test"] = parameters.get("test", False)
        try:
            if index:
                if substitute:
                    self.images.remove_steps_by_order(index)
                    self.config.add_step(index - 1, parameters, validate=True, step_class=step_class)
                    self.steps[index] = (step_name, step_class, parameters)
                    if not self.images.images:
                        return
                    self.runned_steps = index - 1
                else:
                    self.config.add_step(index - 1, parameters, insert=True, validate=True, step_class=step_class)
                    self.steps.insert(index, (step_name, step_class, parameters))

            else:
                if substitute:
                    msg = "To substitute a step you need to provide the index"
                    self.logger.error(msg)
                    raise_value_error(msg)
                self.config.add_step(None, parameters, validate=True, step_class=step_class)
                self.steps.append((step_name, step_class, parameters))
        except (ValidationError, ValueError) as e:
            msg = f"Invalid step parameters: {e}"
            self.logger.error(msg)
            raise ValueError(msg) from e

    def get_step_name(self, step_class: type) -> str:
        """Get the name of the step class.

        Args:
            step_class (type): The class of the step.

        Returns:
            str: The name of the step class.
        """
        key_list = list(STEPS_CLASS_TYPES.keys())
        val_list = list(STEPS_CLASS_TYPES.values())
        return key_list[val_list.index(step_class)]

    def _convert_config_to_steps(self) -> list[tuple[str, type, dict[str, Any]]]:
        """Convert the configuration to steps.

        Returns:
            list[tuple]: The steps of the pipeline.
        """
        steps: list[tuple[str, type, dict[str, Any]]] = []
        raw_step = ("raw", OpenLayer, self.config.general.to_dict(convert_path=False))
        steps.append(raw_step)
        for _, step in enumerate(self.config.steps):
            new_step = (step.name, STEPS_CLASS_TYPES[step.step_name], step.to_dict())
            steps.append(new_step)
        return steps

    def _repr_html_(self) -> str:
        """Generate HTML representation of the pipeline.

        Returns:
            str: The HTML representation of the pipeline.
        """
        return formating_html.pipeline_repr(self)
