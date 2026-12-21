paidiverpy.utils.dask_progress
==============================

.. py:module:: paidiverpy.utils.dask_progress

.. autoapi-nested-parse::

   Progress instrumentation shared by local Dask execution paths.

   ..
       !! processed by numpydoc !!


Classes
-------

.. autoapisummary::

   paidiverpy.utils.dask_progress.DaskProgressCallback


Module Contents
---------------

.. py:class:: DaskProgressCallback(callback: collections.abc.Callable[[int, int, float], None])

   Bases: :py:obj:`dask.callbacks.Callback`


   
   Translate local Dask task completion into a throttled progress callback.
















   ..
       !! processed by numpydoc !!

