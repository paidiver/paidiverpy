Installation
============

Instructions
------------

You can install the package locally or use our docker image.

- **Install the package locally**:


To install it using pip, you can run the following command:

.. code-block:: text

  pip install paidiverpy

You can also build the package from source. To do so, you need to clone the repository and install the package using the following commands:

1. Clone the repository:

.. code-block:: text

  # ssh
  git clone git@github.com:paidiver/paidiverpy.git

  # you can also clone using https
  # git clone https://github.com/paidiver/paidiverpy.git

  cd paidiverpy


2. Install the source checkout and its locked dependencies:

From the repository root, ``uv sync`` creates a virtual environment, installs
the local checkout, and uses ``uv.lock`` to keep dependency versions
reproducible:

.. code-block:: text

  uv sync --locked

Install optional dependencies from the lockfile as needed. For example:

.. code-block:: text

  uv sync --locked --extra notebooks
  uv sync --locked --extra gui
  uv sync --locked --extra custom

The ``custom`` extra provides ``pip`` for custom algorithms that declare
dependencies to be installed automatically. For details and pre-install
options, see :ref:`guide_custom_algorithms`.

- **Use the Docker image**:

You can run **Paidiverpy** using Docker by either building the container locally or pulling a pre-built image from **GitHub Container Registry (GHCR)** or **Docker Hub**.

1. **Option 1: Build the container locally**:

Clone the repository and build the image:

.. code-block:: text

  git clone git@github.com:paidiver/paidiverpy.git
  cd paidiverpy
  docker build -t paidiverpy -f dockerfiles/Dockerfile .

3. **Option 2: Pull from GitHub Container Registry (GHCR)**:

Fetch the latest image from GitHub:

.. code-block:: text

  docker pull ghcr.io/paidiver/paidiverpy:latest
  docker tag ghcr.io/paidiver/paidiverpy:latest paidiverpy:latest

Required and additional dependencies
------------------------------------

Requirement dependencies details can be found `here <https://github.com/paidiver/paidiverpy/blob/main/pyproject.toml>`_. These dependencies will be installed automatically when you install the package.

You may also need to install the following packages (required by opencv-python):

- libgl
- libegl
- libopengl

On Ubuntu/Debian, you can install these packages using the following command:

.. code-block:: text

  sudo apt install -y libgl1 libegl1 libopengl0

To use the browser-based dashboard, install the optional GUI dependencies:

.. code-block:: text

  python -m pip install "paidiverpy[gui]"

The ``gui`` extra provides the FastAPI, Uvicorn, and psutil dependencies used by
the browser dashboard. Install it into the same environment where you run
``paidiverpy --gui``.

For notebook-based workflows, install the optional Jupyter dependencies:

.. code-block:: text

  python -m pip install "paidiverpy[notebooks]"
