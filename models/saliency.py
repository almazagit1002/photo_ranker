import warnings

import torch
import numpy as np
from pathlib import Path
from deepgaze_pytorch import DeepGazeIIE
from pillow_heif import register_heif_opener

from utils.file_loader import load_image_files
from utils.image_utils import load_and_resize_image
from utils.config_loader import load_config
from utils.logger import get_logger


warnings.filterwarnings(
    "ignore",
    message="Arguments other than a weight enum"
)
register_heif_opener()


class SaliencyScorer:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.logger = get_logger(self.__class__.__name__)

        try:
            # --- Load config ---
            self.config = load_config(config_path)

            self.photo_dir = Path(self.config.paths.photo_dir)
            self.device = getattr(self.config.model, "device", None) or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            # --- Initialize model ---
            self._init_model()

        except Exception as e:
            self.logger.error(f"Failed to initialize SaliencyScorer: {e}")
            raise

    # --- MODEL INIT ---
    def _init_model(self):
        try:
            self.logger.info("Initializing DeepGaze model...")

            self.model = DeepGazeIIE(pretrained=True).to(self.device)
            self.model.eval()

            self.logger.info("Saliency model initialized successfully.")

        except Exception as e:
            self.logger.error(f"Error initializing saliency model: {e}")
            raise

    # --- CORE SALIENCY FUNCTION ---
    def compute_saliency(self, image):
        try:
            # Resize to model input
            image = image.resize((224, 224))

            img_tensor = (
                torch.from_numpy(np.array(image))
                .permute(2, 0, 1)
                .float() / 255.0
            ).unsqueeze(0).to(self.device)

            centerbias = torch.zeros((1, 224, 224)).to(self.device)

            with torch.no_grad():
                log_density = self.model(img_tensor, centerbias)

            saliency_map = torch.exp(log_density).cpu().numpy()[0]
            saliency_map = saliency_map / saliency_map.max()

            score = saliency_map.mean()

            return score, saliency_map

        except Exception as e:
            self.logger.error(f"Error computing saliency: {e}")
            return None, None


    def score_image(self, path: Path):

        
        try:
            image = load_and_resize_image(path, max_dim=1024)

            if image is None:
                return None

            score, _ = self.compute_saliency(image)

            self.logger.info(f"{path.name} -> saliency: {score:.4f}")
            return score

        except Exception as e:
            self.logger.error(f"Error scoring image {path.name}: {e}")
            return None


    def run(self):
        try:
            self.logger.info(f"Loading images from {self.photo_dir}...")
            files = load_image_files(self.photo_dir)

            if not files:
                self.logger.warning("No images found.")
                return []

            results = []

            for file in files:
                score = self.score_image(file)

                if score is not None:
                    results.append((file.name, score))

            results.sort(key=lambda x: x[1], reverse=True)

            self.logger.info("\nTop saliency photos:")
            for name, score in results[:10]:
                self.logger.info(f"{name} -> {score:.4f}")

            return results

        except Exception as e:
            self.logger.error(f"Unexpected error during saliency run: {e}")
            return []