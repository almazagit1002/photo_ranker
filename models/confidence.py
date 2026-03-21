# models/confidence.py
import insightface
from insightface.app import FaceAnalysis
from PIL import Image
from pathlib import Path
from pillow_heif import register_heif_opener
import numpy as np
import torch
import warnings

from utils.config_loader import load_config
from utils.logger import get_logger
from utils.image_utils import load_and_resize_image
from utils.file_loader import load_image_files

register_heif_opener()
warnings.filterwarnings("ignore", category=UserWarning)


class ConfidenceScorer:
    """
    Scorer for face detection and confidence using InsightFace.
    Provides a confidence score per image in [0,1].
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.logger = get_logger(self.__class__.__name__)
        try:
            # --- Load config ---
            self.config = load_config(config_path)
            self.photo_dir = Path(self.config.paths.photo_dir)
            self.device = 0 if torch.cuda.is_available() else -1

            # --- Initialize InsightFace ---
            self._init_model()
        except Exception as e:
            self.logger.error(f"Failed to initialize ConfidenceScorer: {e}")
            raise

    def _init_model(self):
        try:
            self.logger.info("Initializing InsightFace model for confidence scoring...")
            self.app = FaceAnalysis(allowed_modules=["detection", "genderage"])
            self.app.prepare(ctx_id=self.device, det_size=(640, 640))
            self.logger.info("InsightFace model initialized successfully.")
        except Exception as e:
            self.logger.error(f"Error initializing InsightFace: {e}")
            raise

    # --- CORE SCORING ---
    def compute_confidence(self, image: Image.Image) -> float:
        """
        Returns the maximum face detection confidence in the image.
        If no face detected, returns 0.0
        """
        try:
            img_np = np.array(image)
            faces = self.app.get(img_np)

            if len(faces) == 0:
                return 0.0

            confs = [face.det_score for face in faces]
            return max(confs)
        except Exception as e:
            self.logger.error(f"Error computing confidence: {e}")
            return 0.0

    # --- PUBLIC API ---
    def score_image(self, path: Path) -> float:
        """
        Score a single image file.
        Returns a float confidence score.
        """
        try:
            image = load_and_resize_image(path, max_dim=1024)
            if image is None:
                self.logger.warning(f"Image {path.name} could not be loaded.")
                return 0.0

            score = self.compute_confidence(image)
            self.logger.info(f"{path.name} -> confidence: {score:.4f}")
            return score
        except Exception as e:
            self.logger.error(f"Error scoring image {path.name}: {e}")
            return 0.0

    # --- PROCESS MULTIPLE IMAGES ---
    def run(self) -> dict:
        """
        Score all images in the configured photo directory.
        Returns a dict {filename: confidence_score}.
        """
        try:
            self.logger.info(f"Loading images from {self.photo_dir}...")
            files = load_image_files(self.photo_dir)
            if not files:
                self.logger.warning("No images found.")
                return {}

            results = {}
            for file in files:
                score = self.score_image(file)
                results[file.name] = score

            self.logger.info("Confidence scoring completed successfully.")
            return results

        except Exception as e:
            self.logger.error(f"Error running confidence scoring: {e}")
            return {}