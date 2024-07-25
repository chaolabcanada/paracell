from abc import ABC, abstractmethod
from paradata import FOV
from typing import List
import numpy as np
import basicpy

"""Independent image preprocessing classes.

Goal is to run preprocessing on FOVs before any analysis.

Will save preprocessed images to disk for later use."""

class PreprocessingStep(ABC):
    """Requires:
    - input_dtype
    - output_dtype
    
    """
    @abstractmethod
    def __call__(self, fov: FOV) -> np.ndarray:
        pass

class Parapipe:
    def __init__(self, pipe: List[PreprocessingStep]):
        self.pipe = pipe
    
    def __call__(self, x: np.ndarray):
        for step in self.pipe:
            x = step(x)
        
        return x

class PyBasicIllumCorr(PreprocessingStep):
    def __init__(self):
        pass

    def __call__(self, fov: FOV) -> np.ndarray:
        pass

    def load(self, parent_path: str):
        # load fitted PyBasic model from pkl
        self._corr = np.load(parent_path, allow_pickle=True)

        # create basic 
        

        pass
    
    
