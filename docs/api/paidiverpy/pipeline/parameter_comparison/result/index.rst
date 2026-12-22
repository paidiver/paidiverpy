paidiverpy.pipeline.parameter_comparison.result
===============================================

.. py:module:: paidiverpy.pipeline.parameter_comparison.result

.. autoapi-nested-parse::

   Core parameter-grid comparison engine.

   ..
       !! processed by numpydoc !!


Classes
-------

.. autoapisummary::

   paidiverpy.pipeline.parameter_comparison.result.CombinationResult
   paidiverpy.pipeline.parameter_comparison.result.StepComparisonResult
   paidiverpy.pipeline.parameter_comparison.result.ParameterComparisonResult
   paidiverpy.pipeline.parameter_comparison.result.SummaryResult
   paidiverpy.pipeline.parameter_comparison.result.ComparisonSummary


Module Contents
---------------

.. py:class:: CombinationResult

   
   Output and metadata for one parameter combination.
















   ..
       !! processed by numpydoc !!

   .. py:property:: succeeded
      :type: bool


      
      Return whether processing completed successfully.
















      ..
          !! processed by numpydoc !!


.. py:class:: StepComparisonResult

   
   Comparison results for one pipeline step.
















   ..
       !! processed by numpydoc !!

.. py:class:: ParameterComparisonResult

   
   Structured, UI-independent results from a parameter comparison.
















   ..
       !! processed by numpydoc !!

   .. py:property:: results_
      :type: tuple[StepComparisonResult, ...]


      
      Expose generated step results using a fitted-result naming convention.
















      ..
          !! processed by numpydoc !!


   .. py:property:: summary
      :type: ComparisonSummary


      
      Set the summary of the comparison.

      This method should be called after the comparison is complete.

      :returns: A summary of the comparison results.
      :rtype: ComparisonSummary















      ..
          !! processed by numpydoc !!


   .. py:property:: selected_params_
      :type: dict[str, dict[str, Any]]


      
      Return a copy of the parameters manually selected for each step.
















      ..
          !! processed by numpydoc !!


   .. py:method:: select(step: str | int, combination: int) -> ParameterComparisonResult

      
      Select one successful combination for a compared step.
















      ..
          !! processed by numpydoc !!


   .. py:method:: get_parameters(step: str | int, combination: int | None = None) -> dict[str, Any]

      
      Return parameters for a combination or the current selection.
















      ..
          !! processed by numpydoc !!


   .. py:method:: apply() -> paidiverpy.pipeline.pipeline.Pipeline

      
      Apply selected parameters and invalidate downstream cached outputs.
















      ..
          !! processed by numpydoc !!


   .. py:method:: export_images(output_path: str | pathlib.Path | None = None, image_format: str = 'png', combinations: str = 'all') -> None

      
      Export full-resolution comparison images using :class:`ImagesLayer`.

      :param output_path: Export root. By default, use the configured output path
                          and create a directory named after this comparison.
      :param image_format: Image format accepted by ``ImagesLayer.save``.
      :param combinations: Export ``"all"`` successful combinations or only
                           combinations chosen with :meth:`select`.















      ..
          !! processed by numpydoc !!


   .. py:method:: export_report(output_path: str | pathlib.Path | None = None) -> None

      
      Export an HTML report containing all comparison results and selections.

      :param output_path: HTML file to create. By default, write ``report.html``
                          inside the comparison's configured output directory.















      ..
          !! processed by numpydoc !!


   .. py:method:: display() -> IPython.display.HTML

      
      Return a rich notebook display for original and candidate images.
















      ..
          !! processed by numpydoc !!


   .. py:method:: pipeline_signature(pipeline: paidiverpy.pipeline.pipeline.Pipeline) -> tuple[tuple[str, type, tuple[tuple[str, object], ...]], ...]
      :staticmethod:


      
      Return structural step identities used to guard explicit application.
















      ..
          !! processed by numpydoc !!


.. py:class:: SummaryResult(/, **data: Any)

   Bases: :py:obj:`paidiverpy.utils.base_model.BaseModel`


   
   Summary of a parameter comparison result.
















   ..
       !! processed by numpydoc !!

.. py:class:: ComparisonSummary

   Bases: :py:obj:`list`\ [\ :py:obj:`SummaryResult`\ ]


   
   Summary of a parameter comparison result.
















   ..
       !! processed by numpydoc !!

