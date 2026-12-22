************************
CLI and Docker Reference
************************

This page documents how to run Paidiverpy from the command line and through
Docker. It is based on the current CLI implementation in the package.


Overview
--------

Paidiverpy exposes a single command-line entrypoint:

.. code-block:: bash

      paidiverpy [OPTIONS]

The CLI supports five main workflows:

1. Run an image-processing pipeline from a YAML configuration file.
2. Validate a configuration file.
3. Run benchmark tests.
4. Launch the browser-based dashboard.
5. Run and export a configured parameter comparison.


CLI Arguments
-------------

You can view all options with:

.. code-block:: bash

      paidiverpy --help

Supported arguments:

- ``-c``, ``--configuration_file`` (string)
     Path to a configuration file. Default: ``./config/config.yml``.

- ``-v``, ``--validate`` (flag)
     Validate the configuration file and exit.

- ``-bt``, ``--benchmark_test`` (JSON string)
     Run benchmark tests using a JSON payload.

- ``--gui`` (flag)
     Launch the Paidiverpy GUI.

- ``--host`` (string)
     Dashboard bind address. Default: ``127.0.0.1``.

- ``--port`` (integer)
     Dashboard port. Default: ``8792``.

- ``--reload`` (flag)
     Reload the dashboard when source files change.

- ``--compare`` (flag)
     Run the ``parameter_comparisons`` object from the configuration instead
     of the normal pipeline.

- ``--output-format`` (string)
     Saved image format for a normal pipeline or parameter comparison.
     Default: ``png``.

- ``--report`` (optional string)
     Write an HTML report for a normal pipeline or parameter comparison. No
     report is generated when this option is omitted. When supplied without a
     path, the default filename is ``pipeline_report.html`` for a pipeline and
     ``comparison_report.html`` for a comparison.


Run a Pipeline
--------------

The most common usage is to run a pipeline from a config file:

.. code-block:: bash

      paidiverpy -c examples/config_files/config_simple.yml

Behavior:

- Loads and executes the configured processing steps.
- Saves images according to the output settings in the configuration.


Validate a Configuration
------------------------

To validate a config file without running the full pipeline:

.. code-block:: bash

      paidiverpy -c examples/config_files/config_simple.yml --validate

This is useful for CI checks and quick local verification.


Run a Parameter Comparison
--------------------------

The comparison must be defined in the YAML configuration. Run it with:

.. code-block:: bash

      paidiverpy -c examples/config_files/config_parameter_comparison.yml --compare

By default, all successful combinations are exported as full-resolution PNG
images to the pipeline's configured ``general.output_path``. The normal
pipeline uses that same destination and format convention. Change the shared
format and request a report with:

.. code-block:: bash

      paidiverpy \
           -c examples/config_files/config_parameter_comparison.yml \
           --compare \
           --output-format tiff \
           --report comparison_report.html

The CLI performs the comparison and export but does not choose or apply a
candidate. Use the Python API or dashboard for interactive selection. See
:ref:`parameter_comparison` for configuration details.

The same options apply to a normal pipeline:

.. code-block:: bash

      paidiverpy -c examples/config_files/config_simple.yml \
           --output-format jpg \
           --report pipeline_report.html


Run Benchmark Tests
-------------------

Benchmark mode accepts a JSON string with benchmark parameters.
Example:

.. code-block:: bash

      paidiverpy \
           -c examples/config_files/config_benchmark.yml \
           -bt '{"cluster_type":"local","cores":[1,2,4],"processes":[1,2,4],"memory":[1,2,4],"scale":[1,2]}'

Expected keys typically include:

- ``cluster_type``
- ``cores``
- ``processes``
- ``memory``
- ``scale``

Tip: quote the full JSON string to avoid shell parsing issues.


Launch the GUI
--------------

GUI mode starts the Paidiverpy web dashboard for interactive execution.

Basic usage:

.. code-block:: bash

      paidiverpy --gui

The bind address and port can be changed, for example:

.. code-block:: bash

      paidiverpy --gui --port 5007 --host 127.0.0.1

Notes:

- Install GUI dependencies with ``pip install "paidiverpy[gui]"``.
- Default dashboard server parameters are:

     - ``--port 8792``
     - ``--host 127.0.0.1``


Docker Reference
----------------

Paidiverpy Docker images use ``paidiverpy`` as the container entrypoint, so
arguments can be passed directly after the image name.

Build locally:

.. code-block:: bash

      docker build -t paidiverpy -f dockerfiles/Dockerfile .

Or pull from GHCR:

.. code-block:: bash

      docker pull ghcr.io/paidiver/paidiverpy:latest
      docker tag ghcr.io/paidiver/paidiverpy:latest paidiverpy:latest


Run Pipeline in Docker
----------------------

For local datasets, mount the paths used by your configuration file:

.. code-block:: bash

      docker run --rm \
           -v <INPUT_PATH>:/app/input/ \
           -v <OUTPUT_PATH>:/app/output/ \
           -v <METADATA_PATH>:/app/metadata/ \
           -v <CONFIG_DIR>:/app/config_files/ \
           paidiverpy -c /app/config_files/<CONFIG_FILE>

Where:

- ``<INPUT_PATH>`` is your host directory with input images.
- ``<OUTPUT_PATH>`` is your host output directory.
- ``<METADATA_PATH>`` is your host directory for metadata files.
- ``<CONFIG_DIR>`` is your host directory containing the YAML config.
- ``<CONFIG_FILE>`` is the config file name.

Important path behavior in Docker:

- When running inside Docker, the CLI uses the basename of the config file and
     resolves it under ``/app/config_files``.
- In practice, mount your config directory to ``/app/config_files`` and pass
     either:

     - ``-c /app/config_files/<CONFIG_FILE>``
     - or ``-c <CONFIG_FILE>``


Remote Object Storage with Docker
---------------------------------

If your input data is read directly from object storage, you may not need local
volume mounts for input data. If you upload results to object storage, provide
credentials through an environment file.

Example:

.. code-block:: bash

      docker run --rm \
           -v <CONFIG_DIR>:/app/config_files/ \
           --env-file .env \
           paidiverpy -c /app/config_files/<CONFIG_FILE>

Example ``.env`` file:

.. code-block:: text

      OS_SECRET=your_secret
      OS_TOKEN=your_token
      OS_ENDPOINT=your_endpoint


Run GUI in Docker
-----------------

To run the GUI in a container and access it from your browser:

.. code-block:: bash

      docker run --rm -p 8792:8792 paidiverpy --gui --host 0.0.0.0 --port 8792

If you use a custom GUI port, map the same port with Docker's ``-p`` option and
``paidiverpy --port``.


Troubleshooting
---------------

- If ``paidiverpy`` is not found:
     ensure the package is installed and your environment is activated.

- If the GUI reports missing optional dependencies:
     install the GUI extra in the active environment (``pip install "paidiverpy[gui]"``).

- If Docker cannot find your configuration:
     verify the config directory is mounted to ``/app/config_files`` and that the
     config filename is correct.

- If input/output paths fail in Docker:
     ensure your YAML paths match mounted container paths (for example,
     ``/app/input`` and ``/app/output``).
