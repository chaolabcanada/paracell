"""
Abstract class definitions and helper functions for analysis/feature extraction.
"""

import inspect
from abc import ABC, abstractmethod
from types import ModuleType
from typing import List, Optional, Type

from paracell.paradata import FOV, Cell


class CellAnalysisMixin(ABC):
    name: str
    prefix: str
    supports_fov_batch: bool = False

    @abstractmethod
    def analyze_cell(self, cell: Cell, fov: FOV) -> bool:
        """Add statistics to a cell.

        Preconditions:
            - The cell should already be segmented.

        Args:
            cell (Cell): Cell to add statistics to.
            fov (FOV): FOV the cell belongs to.

        Return:
            bool: If the analysis was successful.
        """

    def extract_fov_dataframe(self, fov: FOV):
        """Optional FOV-level batched feature extractor for GPU-accelerated models.

        When `supports_fov_batch = True`, returns a pandas DataFrame indexed by
        `METADATA__OutlineIdx` containing all features for every cell in `fov`.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement extract_fov_dataframe"
        )


class ImageAnalysisMixin(ABC):
    @abstractmethod
    def analyze_image(self, fov: FOV):
        pass


class AnalysisMixin(CellAnalysisMixin, ImageAnalysisMixin):
    pass


def get_cell_analysis_classes(
    modules: List[ModuleType], names: Optional[List[str]]
) -> List[Type[CellAnalysisMixin]]:
    """Gets all feature extraction classes from the specified modules
    with the names from the list.

    Args:
        modules (List[ModuleType]): Module with the feature extraction classes.
        names (List[str]): Names of the feature extraction classes we want. If None, all classes are returned.
    Return:
        List[Type[CellAnalysisMixin]]: Feature extraction classes of the names inside modules.
    """

    outputs = []

    def filter_class(cls):
        return (
            inspect.isclass(cls)
            and issubclass(cls, CellAnalysisMixin)
            and cls != CellAnalysisMixin
            and (names is None or cls.name in names)
        )

    for mod in modules:
        filtered_modules = inspect.getmembers(mod, predicate=filter_class)
        # Extend by the classes.
        outputs.extend([x[1] for x in filtered_modules])

    return outputs
