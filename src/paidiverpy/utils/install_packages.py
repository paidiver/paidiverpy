"""Install custom-algorithm dependencies into the active Python environment."""

import subprocess
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from packaging.requirements import InvalidRequirement
from packaging.requirements import Requirement
from paidiverpy.utils.docker import is_running_in_docker


def _normalise_dependencies(dependencies: str | Sequence[str] | None) -> list[str]:
    """Convert supported dependency declarations into individual requirements.

    Args:
        dependencies: A requirement, a legacy comma-separated string, or a sequence
            of requirement strings.

    Returns:
        The normalized requirement strings.

    """
    if dependencies is None:
        return []
    if isinstance(dependencies, str):
        dependency_values = [dependencies]
        try:
            Requirement(dependencies.strip())
        except InvalidRequirement:
            dependency_values = dependencies.split(",")
    elif isinstance(dependencies, Sequence):
        dependency_values = list(dependencies)
    else:
        msg = "Dependencies must be a requirement string or a sequence of requirement strings."
        raise TypeError(msg)

    requirements = []
    for dependency in dependency_values:
        if not isinstance(dependency, str):
            msg = "Each custom dependency must be a string."
            raise TypeError(msg)
        requirement = dependency.strip()
        if not requirement:
            continue
        try:
            Requirement(requirement)
        except InvalidRequirement as exc:
            msg = f"Invalid package requirement: {requirement}"
            raise ValueError(msg) from exc
        requirements.append(requirement)
    return requirements


def _normalise_dependency_paths(dependencies_path: str | Path | Sequence[str | Path] | None) -> list[Path]:
    if dependencies_path is None:
        return []
    if isinstance(dependencies_path, str | Path):
        paths = [Path(dependencies_path)]
    elif isinstance(dependencies_path, Sequence):
        paths = [Path(path) for path in dependencies_path]
    else:
        msg = "Requirements paths must be a path or a sequence of paths."
        raise TypeError(msg)

    if is_running_in_docker():
        return [Path("/app/custom_algorithms") / path.name for path in paths]
    return paths


def check_and_install_dependencies(
    dependencies: str | Sequence[str] | None,
    dependencies_path: str | Path | Sequence[str | Path] | None,
) -> None:
    """Install custom-algorithm requirements before executing the algorithm.

    Requirements are passed to pip together so its resolver can enforce version
    constraints. Requirements files are delegated to pip's ``-r`` handling.
    """
    requirements = _normalise_dependencies(dependencies)
    requirements_paths = _normalise_dependency_paths(dependencies_path)
    if not requirements and not requirements_paths:
        return

    if find_spec("pip") is None:
        msg = (
            "Installing custom-algorithm dependencies requires pip in the active "
            "Python environment. Install the PaidiverPy 'custom' extra, install pip "
            "in this environment, or pre-install the dependencies."
        )
        raise ModuleNotFoundError(msg, name="pip")

    for requirements_path in requirements_paths:
        if not requirements_path.is_file():
            msg = f"Requirements file not found: {requirements_path}"
            raise FileNotFoundError(msg)

    command = [sys.executable, "-m", "pip", "install"]
    for requirements_path in requirements_paths:
        command.extend(["-r", str(requirements_path)])
    command.extend(requirements)
    subprocess.check_call(command)  # noqa: S603


def is_package_installed(package_name: str) -> bool:
    """Check if the package is installed.

    Args:
        package_name (str): The package name.

    Returns:
        bool: Whether the package is installed.
    """
    try:
        version(package_name)
    except PackageNotFoundError:
        return False
    return True
