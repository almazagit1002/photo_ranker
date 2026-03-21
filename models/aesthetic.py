import warnings
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from pillow_heif import register_heif_opener
from transformers import CLIPProcessor
from aesthetics_predictor import AestheticsPredictorV1

from utils.config_loader import load_config
from utils.logger import get_logger
from utils.image_utils import load_and_resize_image

warnings.filterwarnings("ignore")
register_heif_opener()


class AestheticScorer:
    """
    Computes aesthetic scores for images using HuggingFace AestheticsPredictorV1.
    Logs results and handles errors gracefully.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.logger = get_logger(self.__class__.__name__)

        try:
            # --- Load config ---
            self.config = load_config(config_path)
            self.device = getattr(self.config.model, "device", None) or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            self.photo_dir = Path(self.config.paths.photo_dir)

            # Optional: model id override from config
            self.model_id = getattr(
                self.config.model,
                "aesthetic_model_id",
                "shunk031/aesthetics-predictor-v1-vit-large-patch14"
            )

            # --- Initialize models ---
            self._init_model()

        except Exception as e:
            self.logger.error(f"Failed to initialize AestheticScorer: {e}")
            raise

    # --- INIT MODEL ---
    def _init_model(self):
        try:
            self.logger.info(f"Loading aesthetic model: {self.model_id}")

            # HuggingFace CLIP-based aesthetic predictor
            self.predictor = AestheticsPredictorV1.from_pretrained(self.model_id).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(self.model_id)
            self.predictor.eval()

            self.logger.info("Aesthetic model initialized successfully.")

        except Exception as e:
            self.logger.error(f"Error initializing aesthetic model: {e}")
            raise

    # --- CORE SCORING LOGIC ---
    def compute_score(self, image: Image.Image):
        try:
            # Optional: resize large images for efficiency
            image = image.resize((1024, 1024)) if max(image.size) > 1024 else image

            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.predictor(**inputs)
                score = outputs.logits.item()  # scalar score

            return score

        except Exception as e:
            self.logger.error(f"Error computing aesthetic score: {e}")
            return None

    # --- SCORE A SINGLE IMAGE PATH ---
    def score_image(self, path: Path):
        try:
            image = load_and_resize_image(path, max_dim=1024)
            if image is None:
                return None

            score = self.compute_score(image)
            if score is not None:
                self.logger.info(f"{path.name} -> aesthetic: {score:.4f}")

            return score

        except Exception as e:
            self.logger.error(f"Error scoring image {path.name}: {e}")
            return None

    # --- SCORE A CLUSTER OF IMAGES ---
    def score_cluster(self, cluster: list):
        """
        cluster: list of Path objects or image filenames
        Returns a dict with 'image', 'aesthetic_score' for each image
        """
        cluster_scores = []
        for item in cluster:
            path = Path(item) if isinstance(item, str) else item
            score = self.score_image(path)
            cluster_scores.append({
                "image": path.name,
                "aesthetic_score": score
            })
        return cluster_scores

    # --- SCORE ALL IMAGES IN PHOTO DIR (optional) ---
    def run(self):
        try:
            files = [f for f in self.photo_dir.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".heic"]]
            if not files:
                self.logger.warning("No images found in photo_dir")
                return []

            results = []
            for f in files:
                score = self.score_image(f)
                if score is not None:
                    results.append({"image": f.name, "aesthetic_score": score})

            results.sort(key=lambda x: x["aesthetic_score"], reverse=True)
            return results

        except Exception as e:
            self.logger.error(f"Unexpected error during run: {e}")
            return []
