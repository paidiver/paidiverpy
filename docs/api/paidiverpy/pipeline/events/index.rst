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

   Phase lifecycle events identify the phase they report:

   - ``image_loading_started``, ``image_loading_completed``, and
     ``image_loading_failed`` report raw image loading and include
     ``phase="image_loading"``.
   - ``compute_started``, ``compute_completed``, and ``compute_failed`` report
     lazy image materialization and include ``phase="image_computation"``.
   - ``save_started``, ``save_completed``, and ``save_failed`` report image
     export and include ``phase="image_saving"``. These events are emitted by
     direct ``Pipeline.save_images()`` calls as well as ``run(save_images=True)``.
   - Failed phase events include a ``message``. ``step_failed`` also identifies
     the failed step by its name and type.

   A ``step_completed`` event means the step's preparation finished; for lazy
   arrays, it does not mean the transform has been computed. The
   ``compute_completed`` event marks successful materialization.

   Progress updates use ``type="progress"`` and include:

   - ``phase``: one of ``metadata``, ``image_loading``, ``step_preparation``,
     ``image_computation``, ``image_saving``, or ``preview_generation``.
   - ``completed`` and ``unit``: the completed work count and what it counts,
     such as images or Dask tasks.
   - ``total``: the total work count, or omitted when unknown.
   - ``elapsed_seconds``: elapsed time since the phase began, when available.
   - ``estimated_remaining_seconds``: included only when a reliable estimate
     is available and the total is known.

   Counts refer only to their stated unit. Do not interpret Dask task counts
   as image counts unless the tasks have been mapped to images.

   When a pipeline has no custom ``event_callback`` and uses info verbosity,
   progress is rendered automatically with ``tqdm.auto`` in terminals and
   Jupyter notebooks. A custom callback receives events instead and can
   implement its own rendering. Dashboard runs forward these events to the
   dashboard UI.
















   ..
       !! processed by numpydoc !!

   .. py:method:: to_dict() -> dict[str, Any]

      
      Return a JSON-serializable representation without empty fields.
















      ..
          !! processed by numpydoc !!


