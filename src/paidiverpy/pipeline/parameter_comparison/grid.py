"""Core parameter-grid comparison engine."""

import math
from collections.abc import Iterator
from itertools import product
from typing import Any


class ParameterGrid:
    """Deterministically generate the Cartesian product of parameter values.

    Args:
        param_grid: Dictionary of parameter names and lists of values.
    """

    def __init__(self, param_grid: dict[str, list[Any]]):
        if not param_grid:
            msg = "Parameter grid cannot be empty"
            raise ValueError(msg)
        empty = [name for name, values in param_grid.items() if not values]
        if empty:
            msg = f"Parameter grid values cannot be empty: {', '.join(empty)}"
            raise ValueError(msg)
        self.param_grid = {name: list(values) for name, values in param_grid.items()}
        self._keys = tuple(sorted(self.param_grid))

    def __len__(self) -> int:
        """Return the number of parameter combinations."""
        return math.prod(len(self.param_grid[key]) for key in self._keys)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield combinations in deterministic parameter-name order."""
        values = (self.param_grid[key] for key in self._keys)
        for combination in product(*values):
            yield dict(zip(self._keys, combination, strict=True))

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return a generated combination by index."""
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        for current, combination in enumerate(self):
            if current == index:
                return combination
        raise IndexError(index)
