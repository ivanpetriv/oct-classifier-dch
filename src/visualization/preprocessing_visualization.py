
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pipeline.preprocessing.preprocessing_pipeline import PreprocessingPipeline

class PreprocessingStepsVisualizer:
    def __init__(self, pipeline: PreprocessingPipeline):
        self.pipeline = pipeline

    def visualize(
        self,
        image: np.ndarray,
        save_path: Path | None = None,
        predicted_class: str | None = None,
        actual_class: str | None = None,
        confidence: float | None = None,
        font_scale: float = 1.0,
        show: bool = True,
    ) -> None:
        """
        Visualizes the original image and the output of every
        preprocessing step.
        """

        def capture_stage(step, index, image):
            image_stages[step.__class__.__name__] = image.copy()
    
        image_stages: dict[str, np.ndarray] = {
            "Original": image.copy()
        }

        self.pipeline.add_hook("after_step", capture_stage)

        try:
            self.pipeline.execute(image.copy())

            n_stages = len(image_stages)

            fig, axes = plt.subplots(
                1,
                n_stages,
                figsize=(5.5 * n_stages, 6),
            )

            axes = np.atleast_1d(axes)

            for ax, (title, display_array) in zip(
                axes,
                image_stages.items(),
                strict=True,
            ):
                if display_array.dtype.kind in {"f", "c"}:
                    display_array = np.clip(
                        display_array, 0.0, 1.0
                    )
                    display_array = (
                        display_array * 255.0
                    ).astype(np.uint8)

                if display_array.ndim == 2:
                    ax.imshow(display_array, cmap="gray")
                else:
                    ax.imshow(display_array)

                ax.set_title(
                    title,
                    fontsize=22 * font_scale,
                    pad=14,
                )
                ax.axis("off")

            top = 1.0

            if predicted_class is not None:
                title = f"Prediction: {predicted_class}"

                if actual_class is not None:
                    title += f", actual: {actual_class}"

                if confidence is not None:
                    title += f" (Confidence: {confidence * 100:.1f}%)"

                fig.suptitle(
                    title,
                    fontsize=28 * font_scale,
                    fontweight="bold",
                )
                top = 0.90

            fig.tight_layout(rect=(0.0, 0.0, 1.0, top))

            if save_path is not None:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(save_path, bbox_inches="tight")

            if show:
                plt.show()

        finally:
            self.pipeline.remove_hook("after_step")
            plt.close(fig) if "fig" in locals() else None

    @staticmethod
    def load_image(image_path: Path) -> np.ndarray:
        """Loads an image as an 8-bit grayscale NumPy array."""
        with Image.open(image_path) as image:
            return np.array(image.convert("L"), dtype=np.uint8)
