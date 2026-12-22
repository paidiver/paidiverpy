paidiverpy.utils.report
=======================

.. py:module:: paidiverpy.utils.report

.. autoapi-nested-parse::

   Standalone HTML reports for pipelines and parameter comparisons.

   ..
       !! processed by numpydoc !!


Functions
---------

.. autoapisummary::

   paidiverpy.utils.report.export_pipeline_report
   paidiverpy.utils.report.export_comparison_report


Module Contents
---------------

.. py:function:: export_pipeline_report(pipeline: paidiverpy.pipeline.pipeline.Pipeline, output_path: str | pathlib.Path, max_images: int = 12) -> None

   
   Write a pipeline configuration and result report.

   :param pipeline: The pipeline to report on.
   :param output_path: HTML file to create.
   :param max_images: Maximum number of preview images shown for each retained step.















   ..
       !! processed by numpydoc !!

.. py:function:: export_comparison_report(comparison: src.paidiverpy.pipeline.parameter_comparison.parameter_comparison.ParameterComparisonResult, output_path: str | pathlib.Path) -> None

   
   Write a parameter-comparison report including candidates and selections.
















   ..
       !! processed by numpydoc !!

