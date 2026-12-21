paidiverpy.pipeline.events
==========================

.. py:module:: paidiverpy.pipeline.events

.. autoapi-nested-parse::

   Structured execution events emitted by Paidiverpy pipelines.

   ..
       !! processed by numpydoc !!


Classes
-------

.. autoapisummary::

   paidiverpy.pipeline.events.RunEvent


Module Contents
---------------

.. py:class:: RunEvent

   
   A lifecycle or progress event produced while a pipeline executes.

   Progress events use ``type="progress"`` and provide a phase, completed
   count, and unit. ``total`` is ``None`` when it is unknown. Phase lifecycle
   events identify the phase they start, complete, or fail. Elapsed time is
   measured from the start of the phase, and the estimated remaining time is
   omitted unless it can be estimated reliably. Progress counts describe the
   stated unit (for example, images or Dask tasks), not an inferred unit.















   ..
       !! processed by numpydoc !!

   .. py:method:: __post_init__() -> None

      
      Validate progress and phase lifecycle payloads.
















      ..
          !! processed by numpydoc !!


   .. py:method:: to_dict() -> dict[str, Any]

      
      Return a JSON-serializable representation without empty fields.

      :returns: A dictionary representation of the event.
      :rtype: dict[str, Any]















      ..
          !! processed by numpydoc !!


