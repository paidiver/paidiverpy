.. _guide_parameter_comparison:

Choosing processing parameters
==============================

This guide uses a small image sample to compare blur and sharpen parameters,
inspect their full-resolution results, and apply the preferred settings to a
pipeline. For the complete field and method reference, see
:ref:`parameter_comparison`.

1. Begin with a working pipeline
--------------------------------

Parameter comparison is most useful after the ordinary pipeline runs with one
valid set of parameters. Begin with the processing steps you intend to tune:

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

The normal values are still important. When several steps are compared
independently, the normal output of an upstream target becomes the input to a
downstream target.

2. Choose representative images
--------------------------------

Add one comparison object and begin with one image. This keeps the first run
quick and makes large grids easier to diagnose:

.. code-block:: yaml

   parameter_comparisons:
     name: processing_comparison
     strategy: independent
     images:
       first: 1
     steps: []

For a heterogeneous dataset, use a few known filenames instead:

.. code-block:: yaml

   images:
     filenames:
       - dark_image.jpg
       - bright_image.jpg
       - low_contrast_image.jpg

Only one of ``first``, ``indices``, and ``filenames`` can be used.

3. Add small parameter grids
----------------------------

Complete the comparison with a few values around the normal configuration:

.. code-block:: yaml

   parameter_comparisons:
     name: processing_comparison
     strategy: independent
     images:
       first: 1
     steps:
       - step: blur
         param_grid:
           sigma: [0.5, 1.0, 1.5]

       - step: sharpen
         param_grid:
           alpha: [1.0, 1.5, 2.0]
           beta: [-0.5, 0.0]

The blur grid creates three candidates. The sharpen grid creates six because
every ``alpha`` is paired with every ``beta``. The two grids remain
independent, so Paidiverpy does not create 18 cross-step combinations.

4. Run and inspect the comparison
---------------------------------

.. code-block:: python

   from paidiverpy.pipeline import Pipeline

   pipeline = Pipeline(config_file_path="comparison.yml")
   comparison = pipeline.compare_parameters()

In Jupyter, place ``comparison`` on the final line of a cell to display the
original and candidate images. The parameters are also available as data:

.. code-block:: python

   comparison.summary
   comparison.get_parameters("blur", 0)

Combination identifiers start at zero. If processing fails for one candidate,
the gallery and summary retain its error while the remaining candidates can
still be reviewed.

5. Select preferred candidates
-------------------------------

Select by the step name and combination identifier shown in the result:

.. code-block:: python

   comparison.select("blur", 1)
   comparison.select("sharpen", 2)
   comparison.selected_params_

Use the zero-based pipeline index instead of a name when two pipeline steps
have the same name.

6. Export evidence of the decision
----------------------------------

Notebook previews are thumbnails. Export full-resolution images when fine
detail matters:

.. code-block:: python

   comparison.export_images(
       output_path="comparison_output",
       image_format="png",
       combinations="all",
   )

After making selections, a smaller export can contain only the chosen results:

.. code-block:: python

   comparison.export_images(
       output_path="selected_output",
       combinations="selected",
   )

Create an HTML record that can be opened without a notebook:

.. code-block:: python

   comparison.export_report("comparison_report.html")

7. Apply and run the pipeline
-----------------------------

``select()`` records choices but does not change processing parameters.
Apply them explicitly:

.. code-block:: python

   comparison.apply()
   pipeline.run()

Applying selections updates the in-memory pipeline configuration and clears
cached results from the earliest changed step. It does not itself process the
full dataset.

Export the updated configuration when the choice should be reproducible:

.. code-block:: python

   pipeline.export_config("selected_parameters.yml")

Using the dashboard
-------------------

Launch the dashboard with ``paidiverpy --gui`` and open the **Comparison**
settings in the pipeline builder. Add target steps and grids, then use the
**Comparison** tab to run them. The tab displays progress and candidate
images, lets you select and apply candidates, and provides controls for image
and HTML report export.

Troubleshooting
---------------

``Comparison step ... does not exist``
   Check the configured step name or use its zero-based index.

``... is ambiguous; use its index``
   More than one pipeline step has that name. Use the desired step index.

``Unknown parameters``
   A grid key is not supported by the target step's configured mode.

``failed and cannot be selected``
   Inspect that combination's error and parameters. Choose a successful
   candidate or correct the invalid values and rerun the comparison.

``pipeline structure or step modes changed``
   The comparison no longer matches the pipeline. Run a new comparison before
   applying selections.

The complete executable example is available in
`parameter_comparison.ipynb <https://github.com/paidiver/paidiverpy/blob/main/examples/example_notebooks/parameter_comparison.ipynb>`_.

