paidiverpy.pipeline
===================

.. py:module:: paidiverpy.pipeline

.. autoapi-nested-parse::

   
   __init__.py for pipeline module.
















   ..
       !! processed by numpydoc !!


Submodules
----------

.. toctree::
   :maxdepth: 1

   /api/paidiverpy/pipeline/events/index
   /api/paidiverpy/pipeline/parameter_comparison/index
   /api/paidiverpy/pipeline/pipeline_params/index
   /api/paidiverpy/pipeline/progress/index


Classes
-------

.. autoapisummary::

   paidiverpy.pipeline.Pipeline


Package Contents
----------------

.. py:class:: Pipeline(config_params: dict[str, Any] | paidiverpy.config.config_params.ConfigParams | None = None, config_file_path: str | None = None, config: paidiverpy.config.configuration.Configuration | None = None, metadata: paidiverpy.metadata_parser.MetadataParser | None = None, steps: list[tuple[str, type, dict[str, Any]]] | None = None, track_changes: bool | None = None, event_callback: collections.abc.Callable[[paidiverpy.pipeline.events.RunEvent], None] | None = None, logger: logging.Logger | None = None, raise_error: bool = False, verbose: int = 2)

   Bases: :py:obj:`paidiverpy.Paidiverpy`


   
   Pipeline builder class for image preprocessing.

   :param config_params: The configuration parameters.
                         It can contain the following keys / attributes:
                         - input_path (str): The path to the input files.
                         - output_path (str): The path to the output files.
                         - metadata_path (str): The path to the metadata file.
                         - metadata_type (str): The type of the metadata file.
                         - track_changes (bool): Whether to track changes.
                         - n_jobs (int): The number of n_jobs.
   :type config_params: dict | ConfigParams, optional
   :param config_file_path: The path to the configuration file.
   :type config_file_path: str
   :param config: The configuration object.
   :type config: Configuration
   :param metadata: The metadata object.
   :type metadata: MetadataParser
   :param steps: The steps of the pipeline.
   :type steps: list[tuple], optional
   :param track_changes: Whether to track changes. Defaults to None, which means
                         it will be set to the value of the configuration file.
   :type track_changes: bool
   :param event_callback: Optional event observer. When omitted,
                          progress is displayed in the terminal or notebook at info verbosity.
   :type event_callback: Callable[[RunEvent], None] | None
   :param logger: The logger object.
   :type logger: logging.Logger
   :param raise_error: Whether to raise an error.
   :type raise_error: bool
   :param verbose: verbose level (0 = none, 1 = errors/warnings, 2 = info).
   :type verbose: int















   ..
       !! processed by numpydoc !!

   .. py:method:: run(from_step: int | None = None, close_client: bool = True, save_images: bool = False) -> None

      
      Run the pipeline.

      :param from_step: The step to start from. Defaults to None,
                        which means the pipeline will start from the last runned step.
      :type from_step: int, optional
      :param close_client: Whether to close the client. Defaults to True.
      :type close_client: bool, optional
      :param save_images: Whether to save the images after running the pipeline. Defaults to False.
      :type save_images: bool, optional

      :raises ValueError: No steps defined for the pipeline
      :raises ValueError: Invalid step format















      ..
          !! processed by numpydoc !!


   .. py:method:: save_images(step: str | int | None = None, image_format: str = 'png', output_path: str | pathlib.Path | None = None) -> None

      
      Save images and emit progress for completed image writes.
















      ..
          !! processed by numpydoc !!


   .. py:method:: compare_parameters(comparison: paidiverpy.models.parameter_comparison.ParameterComparisonConfig | None = None) -> src.paidiverpy.pipeline.parameter_comparison.parameter_comparison.ParameterComparisonResult

      
      Run a configured parameter comparison without modifying this pipeline.

      :param comparison: An explicit definition or None to use the configured comparison.

      :returns: Structured results for every compared step and parameter combination.















      ..
          !! processed by numpydoc !!


   .. py:method:: emit_event(event: paidiverpy.pipeline.events.RunEvent) -> None

      
      Notify an optional observer without coupling core execution to a UI.

      :param event: The event to emit.
      :type event: RunEvent















      ..
          !! processed by numpydoc !!


   .. py:method:: process_custom_algorithm(step_params: dict[str, Any], config_index: int) -> paidiverpy.custom_layer.custom_layer.CustomLayer

      
      Process a custom algorithm.

      :param step_params: The parameters of the custom algorithm.
      :type step_params: dict
      :param config_index: The index of the configuration.
      :type config_index: int

      :raises ValueError: If the file path is not provided.
      :raises ValueError: If the file does not exist.
      :raises ValueError: If the custom algorithm does not have a 'run' method.

      :returns: An instance of the custom algorithm class.
      :rtype: CustomLayer















      ..
          !! processed by numpydoc !!


   .. py:method:: get_steps_params(step: tuple[str, type, dict[str, Any]] | tuple[str, type]) -> tuple[str, type, dict[str, Any]]

      
      Get the parameters of the step.

      :param step: The step.
      :type step: tuple















      ..
          !! processed by numpydoc !!


   .. py:method:: export_config(output_path: str | None = None) -> str | None

      
      Export the configuration to a yaml file.

      :param output_path: The path to save the configuration file.
      :type output_path: str, optional

      :returns:

                The config file as string if output_path is None,
                    otherwise None.
      :rtype: None | str















      ..
          !! processed by numpydoc !!


   .. py:method:: export_report(output_path: str | pathlib.Path = 'pipeline_report.html', max_images: int = 12) -> None

      
      Export an HTML report containing the pipeline configuration and available results.

      :param output_path: HTML file to create.
      :param max_images: Maximum number of preview images shown for each retained step.















      ..
          !! processed by numpydoc !!


   .. py:method:: add_step(step_name: str, step_class: type, parameters: dict[str, Any], index: int | None = None, substitute: bool = False) -> None

      
      Add a step to the pipeline.

      :param step_name: Name of the step.
      :type step_name: str
      :param step_class: Class of the step.
      :type step_class: str | type
      :param parameters: Parameters for the step.
      :type parameters: dict
      :param index: Index of the step. It is only used when you
                    want to add a step in a specific position. Defaults to None.
      :type index: int, optional
      :param substitute: Whether to substitute the step in the
                         specified index. Defaults to False.
      :type substitute: bool, optional















      ..
          !! processed by numpydoc !!


   .. py:method:: get_step_name(step_class: type) -> str

      
      Get the name of the step class.

      :param step_class: The class of the step.
      :type step_class: type

      :returns: The name of the step class.
      :rtype: str















      ..
          !! processed by numpydoc !!


