"""Configuration models for parameter comparisons."""

from typing import Any
from typing import Literal
from pydantic import Field
from pydantic import model_validator
from paidiverpy.utils.base_model import BaseModel
from paidiverpy.utils import formating_html


class ComparisonImageSelection(BaseModel):
    """Select the images used by a parameter comparison."""

    filenames: list[str] | None = Field(None, description="Image filenames to compare")
    indices: list[int] | None = Field(None, description="Zero-based image indices to compare")
    first: int | None = Field(None, ge=1, description="Use the first number of images")

    @model_validator(mode="after")
    def validate_selector(self) -> "ComparisonImageSelection":
        """Require at most one image-selection mechanism."""
        selectors = [self.filenames is not None, self.indices is not None, self.first is not None]
        if sum(selectors) > 1:
            msg = "Use only one of 'filenames', 'indices', or 'first' to select comparison images"
            raise ValueError(msg)
        if self.filenames is not None and not self.filenames:
            msg = "'filenames' cannot be empty"
            raise ValueError(msg)
        if self.indices is not None and not self.indices:
            msg = "'indices' cannot be empty"
            raise ValueError(msg)
        return self


class ParameterComparisonStep(BaseModel):
    """A pipeline step and the parameter values to compare."""

    step: str | int = Field(description="Pipeline step name or zero-based index")
    param_grid: dict[str, list[Any]] = Field(description="Candidate values for each parameter")

    @model_validator(mode="after")
    def validate_grid(self) -> "ParameterComparisonStep":
        """Reject grids that cannot generate a parameter combination."""
        if not self.param_grid:
            msg = "'param_grid' cannot be empty"
            raise ValueError(msg)
        empty = [name for name, values in self.param_grid.items() if not values]
        if empty:
            msg = f"Parameter grid values cannot be empty: {', '.join(empty)}"
            raise ValueError(msg)
        return self


class ParameterComparisonConfig(BaseModel):
    """Configuration for an independent parameter comparison."""

    name: str = Field(min_length=1, description="Unique comparison name")
    strategy: Literal["independent"] = Field("independent", description="Comparison strategy")
    images: ComparisonImageSelection = Field(default_factory=ComparisonImageSelection)
    steps: list[ParameterComparisonStep] = Field(min_length=1, description="Steps to compare")
    max_combinations: int = Field(100, ge=1, description="Maximum combinations allowed per step")
    max_outputs: int = Field(300, ge=1, description="Maximum generated image outputs")

    def _repr_html_(self) -> str:
        """Generate HTML representation of the configuration.

        Returns:
            str: The HTML representation of the configuration.
        """
        return formating_html.config_repr(self)
