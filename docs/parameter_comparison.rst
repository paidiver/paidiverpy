.. _parameter_comparison:

Parameter comparison
====================

Parameter comparison evaluates several parameter combinations on a small,
representative set of images before those parameters are used for a complete
pipeline run. The comparison does not modify the source pipeline. Parameters
are copied into the pipeline only when :meth:`~paidiverpy.pipeline.parameter_comparison.result.ParameterComparisonResult.apply`
is called.

Paidiverpy currently uses the ``independent`` strategy. Each target step is
compared using the output that the normal pipeline would provide to that step.
Selections from one comparison grid are not fed into another grid, and grids
on different steps are not combined into one large Cartesian product.

For example, with ``raw -> blur -> sharpen``:

* the blur candidates receive the raw images;
* the normal configured blur runs once to provide input to sharpen; and
* the sharpen candidates receive that normal blur output.

See :ref:`guide_parameter_comparison` for a complete walkthrough.

Configuration
-------------

Add one ``parameter_comparisons`` object beside ``general`` and ``steps`` in
the YAML configuration:

.. code-block:: yaml

   general:
     sample_data: benthic_csv
     output_path: ./output
     n_jobs: 1

   steps:
     - colour:
         name: blur
         mode: gaussian_blur
         params:
           sigma: 1.0

     - colour:
         name: sharpen
         mode: sharpen
         params:
           alpha: 1.5
           beta: -0.5

   parameter_comparisons:
     name: processing_comparison
     strategy: independent
     images:
       first: 2
     steps:
       - step: blur
         param_grid:
           sigma: [0.5, 1.0, 1.5]

       - step: sharpen
         param_grid:
           alpha: [1.0, 1.5, 2.0]
           beta: [-0.5, 0.0]

``parameter_comparisons`` accepts the following fields:

``name``
   A non-empty name used in displays and default export paths.

``strategy``
   The comparison strategy. The currently supported value is
   ``independent``.

``images``
   The images evaluated by every grid. Use at most one of ``first``,
   ``indices``, or ``filenames``.

``steps``
   A non-empty list of target steps and their parameter grids. A target can be
   identified by its unique name or zero-based pipeline index. Names are
   easier to read; use an index when a name occurs more than once.

Image selection
~~~~~~~~~~~~~~~

Choose representative images with one of these mutually exclusive forms:

.. code-block:: yaml

   images:
     first: 3

.. code-block:: yaml

   images:
     indices: [0, 4, 8]

.. code-block:: yaml

   images:
     filenames: [image_001.jpg, image_010.jpg]

Repeated filenames or indices are evaluated once. Missing filenames,
out-of-range indices, and requests for more images than are available are
reported before candidate processing begins.

Parameter grids
~~~~~~~~~~~~~~~

Values within one target step form a Cartesian product. This grid produces six
combinations:

.. code-block:: yaml

   param_grid:
     alpha: [1.0, 1.5, 2.0]
     beta: [-0.5, 0.0]

Every parameter name must be accepted by the configured mode. Empty grids and
empty value lists are invalid. Start with a small grid and one or two images,
then expand it only when the initial candidates are useful.

Python API
----------

Run the comparison defined in the configuration:

.. code-block:: python

   from paidiverpy.pipeline import Pipeline

   pipeline = Pipeline(config_file_path="comparison.yml")
   comparison = pipeline.compare_parameters()

In a Jupyter notebook, evaluating ``comparison`` displays the original input
and candidate images. The structured results remain available outside a
notebook:

.. code-block:: python

   comparison.steps
   comparison.results_
   comparison.summary
   comparison.get_parameters("blur", 0)

Each step result contains its original input and a tuple of combinations. A
combination records its identifier, validated parameters, duration, generated
images, and any error. A failed combination remains visible for diagnosis but
cannot be selected.

Selection and application
~~~~~~~~~~~~~~~~~~~~~~~~~

Select one successful combination for each step you want to change:

.. code-block:: python

   comparison.select("blur", 1)
   comparison.select("sharpen", 2)
   comparison.selected_params_

Selection does not modify the pipeline. Apply the choices explicitly and then
run the pipeline:

.. code-block:: python

   comparison.apply()
   pipeline.run()

``apply()`` updates the configuration and invalidates cached images from the
earliest modified step. It rejects the operation if no candidate is selected
or if the pipeline structure or target modes changed after the comparison was
created.

Exporting results
-----------------

Export all successful candidate images at full resolution:

.. code-block:: python

   comparison.export_images(
       output_path="comparison_images",
       image_format="png",
       combinations="all",
   )

The output is grouped by step and combination. To export only choices made
with ``select()``, use ``combinations="selected"``. At least one selection is
required for that mode.

Create a portable HTML report containing the gallery and selections:

.. code-block:: python

   comparison.export_report("comparison_report.html")

HTML reports currently require a local path. Image exports use the same image
saving facilities as :class:`~paidiverpy.images_layer.ImagesLayer`.

Command line
------------

Run and export the configured comparison from the command line:

.. code-block:: bash

   paidiverpy -c comparison.yml --compare

Comparison images use the same ``general.output_path`` and default ``png``
format as normal pipeline image exports. Use the shared ``--output-format``
option to choose another format. Add the shared ``--report`` option when an
HTML report is required:

.. code-block:: bash

   paidiverpy -c comparison.yml --compare \
     --output-format tiff \
     --report comparison_report.html

Passing ``--report`` without a path writes ``comparison_report.html`` below
the configured output directory. Without ``--report``, no report is created.
See :doc:`cli_docker` for the complete CLI reference.

Current constraints
-------------------

* Colour and convert steps can currently be comparison targets.
* The raw image-loading step cannot be compared.
* A name that occurs more than once must be replaced by the pipeline index.
* Each target is independent; selected upstream candidates do not affect a
  downstream comparison.
* A failure in one candidate is retained in the result and does not discard
  successful candidates.

