from pathlib import Path
from typing import List

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}


def load_image_files(directory: str | Path) -> List[Path]:
    """
    Load all supported image files from a directory.

    Args:
        directory (str | Path): Path to the folder containing images

    Returns:
        List[Path]: List of image file paths
    """
    try:
        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        if not directory.is_dir():
            raise ValueError(f"Path is not a directory: {directory}")

        files = [
            file
            for file in directory.iterdir()
            if file.is_file() and file.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]

        if not files:
            print(f"Warning: No supported image files found in {directory}")

        return files

    except Exception as e:
        print(f"Error loading image files from {directory}: {e}")
        return []