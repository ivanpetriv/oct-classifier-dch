import cv2
import numpy as np
import numpy.typing as npt

from .preprocessing_step import PreprocessingStep


class Clahe(PreprocessingStep):
    """
    Applies Contrast-Limited Adaptive Histogram Equalization algorithm
    to equalize the image contrast.
    """
    def __init__(self, clip_limit: float, tile_grid_size: tuple[int, int]):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def preprocess(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size
        )
        return clahe.apply(image)
