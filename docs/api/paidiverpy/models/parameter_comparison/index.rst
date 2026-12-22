paidiverpy.models.parameter_comparison
======================================

.. py:module:: paidiverpy.models.parameter_comparison

.. autoapi-nested-parse::

   Configuration models for parameter comparisons.

   ..
       !! processed by numpydoc !!


Classes
-------

.. autoapisummary::

   paidiverpy.models.parameter_comparison.ComparisonImageSelection
   paidiverpy.models.parameter_comparison.ParameterComparisonStep
   paidiverpy.models.parameter_comparison.ParameterComparisonConfig


Module Contents
---------------

.. py:class:: ComparisonImageSelection(/, **data: Any)

   Bases: :py:obj:`paidiverpy.utils.base_model.BaseModel`


   
   Select the images used by a parameter comparison.
















   ..
       !! processed by numpydoc !!

   .. py:method:: validate_selector() -> ComparisonImageSelection

      
      Require at most one image-selection mechanism.
















      ..
          !! processed by numpydoc !!


.. py:class:: ParameterComparisonStep(/, **data: Any)

   Bases: :py:obj:`paidiverpy.utils.base_model.BaseModel`


   
   A pipeline step and the parameter values to compare.
















   ..
       !! processed by numpydoc !!

   .. py:method:: validate_grid() -> ParameterComparisonStep

      
      Reject grids that cannot generate a parameter combination.
















      ..
          !! processed by numpydoc !!


.. py:class:: ParameterComparisonConfig(/, **data: Any)

   Bases: :py:obj:`paidiverpy.utils.base_model.BaseModel`


   
   Configuration for an independent parameter comparison.
















   ..
       !! processed by numpydoc !!

