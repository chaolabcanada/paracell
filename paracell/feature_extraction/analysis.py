import inspect
from abc import ABC, abstractmethod
from types import ModuleType
from typing import List, Type
from paradata import FOV, Cell

class CellAnalysisMixin(ABC):
    prefix: str

    @classmethod
    @abstractmethod
    def analyze_cell(cls, cell: Cell, fov: FOV) -> bool:
        """Add statistics to a cell.

        Preconditions:
            - The cell should already be segmented.
        Args:
            cell (Cell): Cell to add statistcis to.
            fov (FOV): FOV the cell belongs to.
        Return:
            bool: If the analysis was successful.
        """


class ImageAnalysisMixin(ABC):
    @abstractmethod
    def analyze_image(self, fov: FOV):
        pass


class AnalysisMixin(CellAnalysisMixin, ImageAnalysisMixin):
    pass

def get_cell_analysis_classes(modules: List[ModuleType], prefixes: List[str]) -> List[Type[CellAnalysisMixin]]:
    """Gets all feature extraction classes from the specified modules
    with the prefixes from the list.

    Args:
        modules (List[ModuleType]): Module with the feature extraction classes.
        prefixes (List[str]): Prefixes of the feature extraction classes we want. If None, all classes are returned.
    Return:
        List[Type[CellAnalysisMixin]]: Feature extraction classes of the prefixes inside modules.
    """

    outputs = []

    def filter_class(cls):
        return (inspect.isclass(cls) and 
                issubclass(cls, CellAnalysisMixin) and
                cls != CellAnalysisMixin and
                (prefixes is None or cls.prefix in prefixes))

    for mod in modules:
        filtered_modules = inspect.getmembers(mod, predicate=filter_class)
        # Extend by the classes.
        outputs.extend([x[1] for x in filtered_modules])
    
    return outputs
