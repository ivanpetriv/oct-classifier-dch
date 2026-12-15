import numpy as np
import numpy.typing as npt

from .preprocessing_step import PreprocessingStep


class Cropper(PreprocessingStep):
    def __init__(
        self,
        top: int,
        bottom: int,
        left: int,
        right: int,
    ) -> None:
        """
        Args:
            top: Pixels to remove from the top
            bottom: Pixels to remove from the bottom
            left: Pixels to remove from the left
            right: Pixels to remove from the right
        """
        self.top = top
        self.bottom = bottom
        self.left = left
        self.right = right

    def preprocess(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        img_h, img_w = image.shape[:2]

        y_start = max(0, self.top)
        y_end = min(img_h, img_h - self.bottom)

        x_start = max(0, self.left)
        x_end = min(img_w, img_w - self.right)

        return image[y_start:y_end, x_start:x_end]