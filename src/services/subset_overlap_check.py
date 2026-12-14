import os
from pathlib import Path


def check_overlap_between_subsets(subset_1_path: Path, subset_2_path: Path) -> int:
    """Checks the two subsets (train and test) for patient overlap.
    Works only if the image name has a format CLASS-PATIENT_ID-ORDER.

    Args:
        subset_1_path (Path): Path to the first subset.
        subset_2_path (Path): Path to the second subset.

    Returns:
        int: Number of overlapped patients.
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

    def get_patients(directory: Path):
        """Recursively gets all images from a folder."""
        if not directory.is_dir():
            raise FileNotFoundError(f"Not an existing directory: {directory}")
        
        patients: set[str] = set()
        skipped: int = 0
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            parts = path.stem.rsplit("-", 2)
            if len(parts) != 3 or not parts[1] or not parts[2].isdigit():
                skipped += 1
                continue

            patients.add(parts[1])

        if skipped:
            print(
                f"{skipped} image(s) in {directory} did not match "
                "CLASS-PATIENT_ID-ORDER and were ignored."
            )
        return patients

    overlap = get_patients(subset_1_path) & get_patients(subset_2_path)
    return len(overlap)
