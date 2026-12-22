paidiverpy.pipeline.parameter_comparison.grid
=============================================

.. py:module:: paidiverpy.pipeline.parameter_comparison.grid

.. autoapi-nested-parse::

   Core parameter-grid comparison engine.

   ..
       !! processed by numpydoc !!


Classes
-------

.. autoapisummary::

   paidiverpy.pipeline.parameter_comparison.grid.ParameterGrid


Module Contents
---------------

.. py:class:: ParameterGrid(param_grid: dict[str, list[Any]])

   
   Deterministically generate the Cartesian product of parameter values.

   :param param_grid: Dictionary of parameter names and lists of values.















   ..
       !! processed by numpydoc !!

   .. py:method:: __len__() -> int

      
      Return the number of parameter combinations.
















      ..
          !! processed by numpydoc !!


   .. py:method:: __iter__() -> collections.abc.Iterator[dict[str, Any]]

      
      Yield combinations in deterministic parameter-name order.
















      ..
          !! processed by numpydoc !!


   .. py:method:: __getitem__(index: int) -> dict[str, Any]

      
      Return a generated combination by index.
















      ..
          !! processed by numpydoc !!


