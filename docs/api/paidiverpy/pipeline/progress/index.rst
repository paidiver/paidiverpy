paidiverpy.pipeline.progress
============================

.. py:module:: paidiverpy.pipeline.progress

.. autoapi-nested-parse::

   Terminal and notebook rendering for pipeline progress events.

   ..
       !! processed by numpydoc !!


Classes
-------

.. autoapisummary::

   paidiverpy.pipeline.progress.ProgressObserver


Module Contents
---------------

.. py:class:: ProgressObserver

   
   Render pipeline events as terminal or notebook progress bars.
















   ..
       !! processed by numpydoc !!

   .. py:method:: __call__(event: paidiverpy.pipeline.events.RunEvent) -> None

      
      Update the active bar from a pipeline event.

      :param event: The event to process.
      :type event: RunEvent















      ..
          !! processed by numpydoc !!


   .. py:method:: close() -> None

      
      Close the current progress display, if one is active.
















      ..
          !! processed by numpydoc !!


