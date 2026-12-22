.. _guide_parameter_comparison:

Choosing processing parameters visually
=======================================

Image processing rarely has one set of parameters that works equally well for
all datasets. The parameter comparison feature lets you test several values on
a small selection of images, inspect the results side by side, and apply your
preferred settings to a Paidiverpy pipeline.

This guide demonstrates a blur and sharpen comparison. For configuration fields,
API details and limitations, see :ref:`parameter_comparison`.

What you will do
----------------

You will:

* Start with an existing, working processing pipeline.
* Choose a representative subset of images.
* Define parameter grids for two processing steps.
* Run the comparison and inspect candidate images.
* Select and apply preferred parameter combinations.
* Export the images, HTML report and updated configuration.

1. Configure the processing pipeline
------------------------------------

Create a file called ``comparison.yml`` with a normal processing pipeline:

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

These normal parameter values remain important: the comparison evaluates each
target step independently, using the input that the normal pipeline would
provide at that point.

2. Choose images and parameter values
-------------------------------------

Add the following section to the same YAML file:

.. code-block:: yaml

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

This configuration compares three blur combinations and six sharpen
combinations on the first two images. The sharpen grid is the Cartesian product
of its ``alpha`` and ``beta`` values (3 x 2 = 6). The two step grids are **not**
combined into 18 multi-step configurations.

Instead of ``first``, you can specify particular zero-based indices or image
filenames:

.. code-block:: yaml

   images:
     indices: [0, 4, 8]

.. code-block:: yaml

   images:
     filenames: [image_001.jpg, image_010.jpg]

Use only one of ``first``, ``indices`` or ``filenames``. A small but diverse
sample is usually more informative than a large number of similar images.

The same structure works for ``library`` steps and custom algorithms with
``processing_type: image``: grid keys vary values in the target step's
``params`` mapping. Dataset custom algorithms are not comparison targets
because their output may no longer align one-to-one with the selected images.

3. Run the comparison
---------------------

.. code-block:: python

   from paidiverpy.pipeline import Pipeline

   pipeline = Pipeline(config_file_path="comparison.yml")
   comparison = pipeline.compare_parameters()

The comparison does not modify the source pipeline. In Jupyter, display the
comparison by placing the object on the final line of a notebook cell:

.. code-block:: python

   comparison

The HTML representation shows input images and the generated candidates,
allowing visual inspection without saving each image manually.

4. Inspect the results
----------------------

You can also inspect the comparison programmatically:

.. code-block:: python

   comparison.steps
   comparison.summary
   comparison.results_
   comparison.get_parameters("blur", 0)

Combination identifiers start at zero. Each candidate records its validated
parameters, processing duration, generated images and any processing error.
A failed candidate remains available for diagnosis, but cannot be selected.

.. note::

   The comparison uses the **normal configured output** of earlier steps as
   input to later steps. For ``raw -> blur -> sharpen``, the blur candidates
   use raw images, while sharpen candidates use images produced by the normal
   blur setting (``sigma: 1.0``). Choosing a blur candidate does not rerun
   the sharpen grid with that candidate's output.

5. Select preferred combinations
--------------------------------

Once you have identified the candidates you prefer, select them using the step
name and combination identifier:

.. code-block:: python

   comparison.select("blur", 1)
   comparison.select("sharpen", 2)

   comparison.selected_params_

You can use a zero-based pipeline step index instead of a name, particularly
when the same step name occurs more than once.

.. important::

   ``select()`` only records your choices. It does **not** change the pipeline
   configuration or run the full dataset.

6. Export comparison results
----------------------------

Export all successful candidates at full resolution:

.. code-block:: python

   comparison.export_images(
       output_path="comparison_output",
       image_format="png",
       combinations="all",
   )

Or export only your selected candidates:

.. code-block:: python

   comparison.export_images(
       output_path="selected_output",
       image_format="png",
       combinations="selected",
   )

The ``selected`` mode requires at least one selection. Image exports are
organised by step and parameter combination.

To create a standalone HTML report containing the gallery and selections:

.. code-block:: python

   comparison.export_report("comparison_report.html")

The HTML report can be shared with collaborators who do not use Jupyter.
Report export currently requires a local file path.

7. Apply the parameters
-----------------------

After reviewing the results, apply your selections to the in-memory pipeline
configuration:

.. code-block:: python

   comparison.apply()

This updates the selected step parameters and invalidates cached images from
the earliest modified step. It does not itself process the full dataset.

To retain the updated configuration and run the full pipeline:

.. code-block:: python

   pipeline.export_config("selected_parameters.yml")
   pipeline.run()

Exporting the configuration helps make the chosen processing settings
reproducible.

Alternative: command-line workflow
----------------------------------

You can run the configured comparison without writing a Python script:

.. code-block:: console

   paidiverpy -c comparison.yml --compare

To change the exported image format and generate an HTML report:

.. code-block:: console

   paidiverpy -c comparison.yml --compare \
       --output-format tiff \
       --report comparison_report.html

See :doc:`../../cli_docker` for the complete CLI reference.

Alternative: graphical interface
--------------------------------

Launch the dashboard with:

.. code-block:: console

   paidiverpy --gui

Use the **Comparison** settings in the pipeline builder to configure target
steps and parameter grids. The **Comparison** tab can run comparisons, display
candidate images, select and apply results, and export images and HTML reports.

Troubleshooting
---------------

**A comparison step cannot be found**
   Verify the step name in the ordinary ``steps`` configuration, or use its
   zero-based pipeline index.

**A step name is ambiguous**
   Multiple steps have the same name. Identify the intended step by index.

**Unknown parameters**
   The parameter grid contains a name unsupported by the target processing
   mode. Check the mode's parameter definitions.

**A candidate failed**
   Inspect its error and parameter values. Choose another successful candidate
   or correct the grid and rerun the comparison.

**The pipeline structure or step modes changed**
   The previous comparison is no longer applicable. Create a new comparison
   before applying selections.

**The comparison is slow**
   Begin with one or two representative images and a small number of values
   per parameter. The number of combinations within a step is the product of
   the lengths of its parameter lists.

Further reading
---------------

See :ref:`parameter_comparison` for the full feature reference and the
`example notebook <https://github.com/paidiver/paidiverpy/blob/253-implement-parameter-grid-search-and-visual-comparison-of-processing-results/examples/example_notebooks/parameter_comparison.ipynb>`_
for an interactive workflow.
