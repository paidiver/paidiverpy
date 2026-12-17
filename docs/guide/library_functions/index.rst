.. _guide_library_functions:

Using OpenCV and scikit-image functions
========================================

The ``library`` layer lets a pipeline call public functions from OpenCV and
scikit-image without writing a custom Paidiverpy class. Each configured
function is invoked for every image and must return an image as a NumPy array.
Color images normally use RGB or RGBA channel ordering. The library layer does
not automatically reorder channels for a selected function.

OpenCV example
--------------

Create a configuration such as ``config_library.yml``:

.. code-block:: yaml

   general:
     sample_data: plankton_csv
     output_path: ./output
     n_jobs: 1

   steps:
     - library:
         name: opencv_blur
         library: opencv
         function: GaussianBlur
         params:
           ksize:
             $tuple: [5, 5]
           sigmaX: 1.0

Run it using the normal pipeline API:

.. code-block:: python

   from paidiverpy.pipeline import Pipeline

   pipeline = Pipeline(config_file_path="config_library.yml")
   pipeline.run()

OpenCV channel order
--------------------

Choose OpenCV conversion codes to match the channel order of the image passed
to the function. For example, ``COLOR_RGB2GRAY`` is appropriate when converting
a Paidiverpy RGB image to grayscale. Some OpenCV functions return BGR color
images. Convert those results back to RGB/RGBA before using them as the final
color image in the pipeline.

For an 8-bit RGB image, the following steps convert to grayscale, apply an
OpenCV color map (which returns BGR), then convert the result back to RGB:

.. code-block:: yaml

   steps:
     - library:
         name: grayscale_from_rgb
         library: opencv
         function: cvtColor
         params:
           code:
             $ref: cv2.COLOR_RGB2GRAY

     - library:
         name: apply_color_map
         library: opencv
         function: applyColorMap
         params:
           colormap:
             $ref: cv2.COLORMAP_JET

     - library:
         name: convert_bgr_to_rgb
         library: opencv
         function: cvtColor
         params:
           code:
             $ref: cv2.COLOR_BGR2RGB

Intermediate steps may use another channel order or color space when the next
step expects it. Ensure the final color-image result is RGB/RGBA. Operations
that do not depend on channel meaning, such as Gaussian blur, generally do
not need a channel swap.

scikit-image example
--------------------

Function paths are relative to ``skimage``:

.. code-block:: yaml

   steps:
     - library:
         name: skimage_blur
         library: skimage
         function: filters.gaussian
         params:
           sigma: 1.5
           channel_axis: -1
           preserve_range: true

Special YAML values
-------------------

YAML lists remain Python lists. Use ``$tuple`` when an API requires a tuple:

.. code-block:: yaml

   ksize:
     $tuple: [5, 5]

Use ``$ref`` when a parameter requires an imported constant, dtype, or public
callable:

.. code-block:: yaml

   borderType:
     $ref: cv2.BORDER_REFLECT

References may start with ``cv2``, ``skimage``, ``numpy``, or ``np``. Private
symbols and other packages are rejected.

Selecting an image result
-------------------------

Some functions return more than one value. ``cv2.threshold``, for example,
returns the calculated threshold followed by the output image. Select the
image using ``result_index``:

.. code-block:: yaml

   - library:
       name: threshold
       library: opencv
       function: threshold
       result_index: 1
       params:
         thresh: 127
         maxval: 255
         type:
           $ref: cv2.THRESH_BINARY

When the image is not the first argument, set ``image_param`` to its keyword
name. The same key must not also appear under ``params``.

Limitations
-----------

The layer is for image-to-image functions. It rejects scalar results, empty
arrays, object arrays, and arrays with dimensions other than two or three.
Functions producing measurements, tables, feature collections, or a different
output size for every image are not compatible with this layer. OpenCV colour
functions may use BGR ordering, while Paidiverpy images are normally RGB. Use
explicit conversions when required, as shown above. scikit-image may return
floating-point arrays, and the returned dtype and value range are preserved.

The notebook tutorial compares the original image and both blur results
side by side. It also plots where pixel values changed and prints the mean
absolute difference after each step. Open it in the
`online viewer <https://nbviewer.org/github/paidiver/paidiverpy/blob/main/examples/example_notebooks/library_layer_tutorial.ipynb>`_
or find it in the :doc:`gallery <../../gallery>`.
