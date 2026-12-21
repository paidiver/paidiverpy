"""Modern web dashboard for building and running Paidiverpy pipelines."""

from __future__ import annotations
from importlib.util import find_spec

_GUI_MODULES = ("fastapi", "psutil", "uvicorn")


def run(host: str = "127.0.0.1", port: int = 8792, reload: bool = False) -> None:
    """Start the optional dashboard server."""
    missing_modules = [module for module in _GUI_MODULES if find_spec(module) is None]
    if missing_modules:
        missing = ", ".join(missing_modules)
        msg = (
            f"The dashboard is missing optional dependencies: {missing}. "
            "Install them in the PaidiverPy environment with: "
            "python -m pip install 'paidiverpy[gui]'"
        )
        raise RuntimeError(msg)

    try:
        import uvicorn  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on optional install
        msg = "Could not import the dashboard dependencies. Reinstall them with: pip install 'paidiverpy[gui]'"
        raise RuntimeError(msg) from exc

    uvicorn.run("paidiverpy.dashboard.app:app", host=host, port=port, reload=reload)


__all__ = ["run"]
