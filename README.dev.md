# Developer Guide – `paidiverpy`

This document contains guidelines and instructions for contributors and maintainers of **`paidiverpy`**.
For user-facing documentation, see [README.rst](README.rst).

---

## Supported Python Versions

* 3.10
* 3.11
* 3.12
* 3.13

---

## Installation for Development

### 1. Clone the repository

```bash
# SSH
git clone git@github.com:paidiver/paidiverpy.git

# HTTPS
# git clone https://github.com/paidiver/paidiverpy.git

cd paidiverpy
```

### 2. Create an environment and install the package

#### Option A: uv

```bash
uv sync --locked --extra dev --extra test --extra gui
```

This creates a project-local `.venv` and installs the locked development and
test dependencies. Add `--extra docs` or `--extra notebooks` when you need to
build the documentation or run the example notebooks.

#### Option B: Conda

```bash
conda env create -f environment.yml
conda activate Paidiverpy

python -m pip install -e ".[dev,test,gui]"
```

The Conda environment remains available for contributors who prefer it. Pip
also remains supported for installing Paidiverpy outside a uv-managed project
environment.

---

## Testing

Run tests with:

```bash
uv run --locked pytest -v
```

### Coverage

```bash
uv run --locked coverage run
uv run --locked coverage report
```

HTML and other output formats are available. See `coverage help`.

---

## Linting & Code Style

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting.

```bash
# lint check
uv run --locked ruff check .

# lint with auto-fix
uv run --locked ruff check . --fix
```

Enable git pre-commit hook for automatic linting:

```bash
git config --local core.hooksPath .githooks
```

### Dashboard HTML and JavaScript

The lint CI checks HTML and JavaScript formatting with Prettier. Its scripts
cover the dashboard and shared utility static files under
`src/paidiverpy/dashboard/static/` and `src/paidiverpy/utils/static/`.

After editing those files, install the pinned Node.js dependencies and format
the files:

```bash
npm ci
npm run format:frontend
```

Check formatting locally with the same command CI uses:

```bash
npm run check:frontend
```

---

## Documentation

* Documentation lives in [`docs/`](docs/).
* Generated with **Sphinx** and the **ReadTheDocs theme**.
* API docs are generated with [AutoAPI](https://sphinx-autoapi.readthedocs.io/).

Build locally:

```bash
uv run --locked make -C docs html
```

Or, without `make`:

```bash
uv run --locked sphinx-build -b html docs docs/_build/html
```

Check for undocumented objects:

```bash
uv run --locked make -C docs coverage
cat docs/_build/coverage/python.txt
```

---

## Versioning

We use [semantic versioning](https://guide.esciencecenter.nl/#/best_practices/releases?id=semantic-versioning).
Version is managed in `pyproject.toml` with [bump-my-version](https://github.com/callowayproject/bump-my-version).

Examples:

```bash
uv run --locked bump-my-version bump major  # 0.3.2 → 1.0.0
uv run --locked bump-my-version bump minor  # 0.3.2 → 0.4.0
uv run --locked bump-my-version bump patch  # 0.3.2 → 0.3.3
```

---

## Release Process

Releases consist of three parts:

### 1. Preparation

* Update [CHANGELOG.md](CHANGELOG.md).
* Verify [`CITATION.cff`](CITATION.cff).
* Bump version.
* Run tests:

  ```bash
  uv run --locked pytest -v
  ```

### 2. Publish to PyPI


The publish to pypi is handled via GitHub Actions. See [.github/workflows/release.yml](.github/workflows/release.yml) for details.


### 3. GitHub Release

Create a [new release](https://github.com/paidiver/paidiverpy/releases/new) on GitHub.
This also triggers Zenodo to mint a DOI snapshot.

---

## Additional Development Notes

* **Logging**: use the `logging` module (not `print`).
* **CI**: tests run via GitHub Actions across all supported Python versions.
* **Policies**: see [CODE\_OF\_CONDUCT.md](CODE_OF_CONDUCT.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
