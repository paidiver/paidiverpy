paidiverpy.pipeline.parameter_comparison.comparison
===================================================

.. py:module:: paidiverpy.pipeline.parameter_comparison.comparison

.. autoapi-nested-parse::

   Core parameter-grid comparison engine.

   ..
       !! processed by numpydoc !!


Classes
-------

.. autoapisummary::

   paidiverpy.pipeline.parameter_comparison.comparison.ParameterComparison


Module Contents
---------------

.. py:class:: ParameterComparison(pipeline: paidiverpy.pipeline.pipeline.Pipeline, config: paidiverpy.models.parameter_comparison.ParameterComparisonConfig)

   
   Run independent parameter grids without mutating the source pipeline.
















   ..
       !! processed by numpydoc !!

   .. py:method:: run() -> paidiverpy.pipeline.parameter_comparison.result.ParameterComparisonResult

      
      Run normal prefix steps and compare each configured target independently.
















      ..
          !! processed by numpydoc !!


