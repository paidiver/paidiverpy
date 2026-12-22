.. _parameter_comparison:

Parameter comparison
====================

Paidiverpy can evaluate different processing parameters on a representative
subset of images before running the full pipeline. Results can be inspected
visually, exported, and selectively applied to the pipeline configuration.

Each target step is compared independently. The input to each comparison is
the image output that the normal pipeline would provide to that step; selected
candidates from upstream grids do not feed downstream grids.

For a complete walkthrough, see :ref:`guide_parameter_comparison`.

Configuration
-------------

Define ``parameter_comparisons`` alongside ``general`` and ``steps`` in your
pipeline YAML file:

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

``name``
   Optional comparison name used in displays and default export paths.
   The default is ``parameter_comparison``.

``images``
   Image selection shared by all target grids. Choose at most one of
   ``first``, ``indices`` or ``filenames``.

``steps``
   Non-empty list of target steps. Each entry identifies a pipeline step by
   unique name or zero-based index and supplies a ``param_grid``.

Image selection
~~~~~~~~~~~~~~~

.. code-block:: yaml

   images:
     first: 3

.. code-block:: yaml

   images:
     indices: [0, 4, 8]

.. code-block:: yaml

   images:
     filenames: [image_001.jpg, image_010.jpg]

Repeated indices or filenames are evaluated once. Missing filenames,
out-of-range indices, and requests exceeding the available image count are
reported before candidate processing.

Parameter grids
~~~~~~~~~~~~~~~

The values within a target step form a Cartesian product:

.. code-block:: yaml

   param_grid:
     alpha: [1.0, 1.5, 2.0]
     beta: [-0.5, 0.0]

This produces six candidates for that step. Separate target steps do not form
a combined Cartesian product. For colour and convert steps, parameter names
must be supported by the configured processing mode. Library and custom grids
vary values inside the step's ``params`` mapping. Empty grids and empty value
lists are invalid.

Library and custom steps
~~~~~~~~~~~~~~~~~~~~~~~~

Library functions and image-processing custom algorithms can be comparison
targets in the same way as built-in steps. For example:

.. code-block:: yaml

   steps:
     - library:
         name: library_blur
         library: opencv
         function: GaussianBlur
         params:
           ksize: {$tuple: [3, 3]}
           sigmaX: 1.0
     - custom:
         name: normalise
         file_path: ./custom.py
         class_name: NormaliseImages
         processing_type: image
         params:
           lower: 0.0

   parameter_comparisons:
     steps:
       - step: library_blur
         param_grid:
           sigmaX: [0.5, 1.5]
       - step: normalise
         param_grid:
           lower: [0.0, -1.0]

Custom dependencies are prepared once before comparison execution. Dataset
custom algorithms are not supported because they can change image membership
or alignment; use a custom step with ``processing_type: image``.

Python API
----------

.. code-block:: python

   from paidiverpy.pipeline import Pipeline

   pipeline = Pipeline(config_file_path="comparison.yml")
   comparison = pipeline.compare_parameters()

In a Jupyter notebook, evaluate ``comparison`` as the final expression in a
cell to display the comparison gallery. Structured results are also available:

.. code-block:: python

   comparison.steps
   comparison.results_
   comparison.summary
   comparison.get_parameters("blur", 0)

Each combination records its identifier, validated parameters, duration,
output images and any error. Failed candidates remain visible for diagnosis
but cannot be selected.

Selecting and applying candidates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   comparison.select("blur", 1)
   comparison.select("sharpen", 2)
   comparison.selected_params_

Selection does not modify the pipeline. To update its configuration:

.. code-block:: python

   comparison.apply()
   pipeline.export_config("selected_parameters.yml")
   pipeline.run()

``apply()`` updates the selected parameters and invalidates cached images
from the earliest changed step. It rejects application without a selection,
or when the pipeline structure or target modes have changed since comparison.

Exporting results
-----------------

Export all successful candidate images at full resolution:

.. code-block:: python

   comparison.export_images(
       output_path="comparison_images",
       image_format="png",
       combinations="all",
   )

Use ``combinations="selected"`` to export only selected candidates; this
requires at least one selection. Output images are grouped by step and
combination.

Generate a standalone HTML report:

.. code-block:: python

   comparison.export_report("comparison_report.html")

HTML reports currently require a local path. Image exports use the same image
saving facilities as :class:`~paidiverpy.images_layer.ImagesLayer`.

Command-line interface
----------------------

.. code-block:: console

   paidiverpy -c comparison.yml --compare

The CLI uses ``general.output_path`` and exports images as PNG by default.
Use ``--output-format`` to choose another image format. To export an HTML
report, add ``--report``:

.. code-block:: console

   paidiverpy -c comparison.yml --compare \
       --output-format tiff \
       --report comparison_report.html

Passing ``--report`` without a path writes ``comparison_report.html`` below
the configured output directory. Without ``--report``, no report is created.
See :doc:`cli_docker` for additional CLI options.

Current limitations
-------------------

* Colour, convert, library, and image-processing custom steps can be targets.
* Dataset custom steps cannot be compared.
* The raw image-loading step cannot be compared.
* Duplicate step names must be disambiguated using pipeline indices.
* Comparisons are independent across target steps.
* Failed candidates are retained in results, without discarding successful
  candidates.

For a practical example, see :ref:`guide_parameter_comparison`.
