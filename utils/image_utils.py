from PIL import Image
from pathlib import Path
import logging

logger = logging.getLogger("ImageUtils")

def load_and_resize_image(path: Path, max_dim: int = 1024) -> Image.Image | None:
    """
    Load an image from disk and optionally downscale it if it's very large.

    Args:
        path (Path): Path to the image file.
        max_dim (int, optional): Maximum width or height. Defaults to 1024.

    Returns:
        PIL.Image.Image | None: Resized image or None if an error occurred.
    """
    try:
        img = Image.open(path).convert("RGB")

        # Downscale only if needed
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim))  # preserves aspect ratio
            logger.info(f"Resized {path.name} to {img.size}")

        return img

    except Exception as e:
        logger.error(f"Failed to load image {path.name}: {e}")
        return None