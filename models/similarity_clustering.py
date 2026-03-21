import os
import torch
import clip
from PIL import Image
from pathlib import Path
from insightface.app import FaceAnalysis
import numpy as np
import faiss
from pillow_heif import register_heif_opener

from utils.file_loader import load_image_files
from utils.image_utils import load_and_resize_image
from utils.config_loader import load_config
from utils.logger import get_logger

register_heif_opener()
os.environ["INSIGHTFACE_VERBOSE"] = "0"


class PhotoClusterer:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.logger = get_logger(self.__class__.__name__)
        try:
            # --- Load config ---
            self.config = load_config(config_path)

            self.photo_dir = Path(self.config.paths.photo_dir)
            self.similarity_threshold = self.config.clustering.similarity_threshold
            self.neighbors = self.config.clustering.neighbors
            self.device = getattr(self.config.model, "device", None) or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            # --- Initialize models ---
            self._init_models()

        except Exception as e:
            self.logger.error(f"Failed to initialize PhotoClusterer: {e}")
            raise  # stop if config or model loading fails

    # --- INITIALIZE MODELS ---
    def _init_models(self):
        try:
            self.logger.info("Initializing models...")

            # InsightFace
            self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"])
            self.app.prepare(
                ctx_id=0 if torch.cuda.is_available() else -1,
                det_size=(640, 640),
            )

            # CLIP
            self.clip_model, self.clip_preprocess = clip.load("ViT-L/14", device=self.device)
            self.clip_model.eval()

            self.logger.info("Models initialized successfully.")
        except Exception as e:
            self.logger.error(f"Error initializing models: {e}")
            raise

    # --- EMBEDDING LOGIC ---
    def get_embedding(self, path: Path):
        pil_img = load_and_resize_image(path, max_dim=1024)
        if pil_img is None:
            return None

        img_input = self.clip_preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_features = self.clip_model.encode_image(img_input)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy()[0]

    # --- GROUPING LOGIC ---
    def build_clusters(self, embeddings, files):
        try:
            self.logger.info("Building similarity index...")

            embeddings = embeddings.astype("float32")
            faiss.normalize_L2(embeddings)

            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)

            similarities, indices = index.search(embeddings, self.neighbors)

            visited = set()
            clusters = []

            for i in range(len(files)):
                if i in visited:
                    continue

                cluster = [files[i]]
                visited.add(i)

                for sim, j in zip(similarities[i], indices[i]):
                    if j == i:
                        continue
                    if sim >= self.similarity_threshold:
                        cluster.append(files[j])
                        visited.add(j)

                # Append cluster even if it has only 1 image
                clusters.append(cluster)

            return clusters

        except Exception as e:
            self.logger.error(f"Error building clusters: {e}")
            return []

    # --- MAIN PROCESS ---
    def run(self):
        try:
            self.logger.info(f"Loading images from {self.photo_dir}...")
            files = load_image_files(self.photo_dir)

            if not files:
                self.logger.warning("No images found.")
                return

            embeddings = []
            for file in files:
                emb = self.get_embedding(file)
                if emb is not None:
                    embeddings.append(emb)
                self.logger.info(f"Processed {file.name}")

            if not embeddings:
                self.logger.warning("No embeddings generated.")
                return

            embeddings = np.array(embeddings)
            self.logger.info("Clustering photos...")
            clusters = self.build_clusters(embeddings, [f.name for f in files])

            if not clusters:
                self.logger.info("No similar photos detected.")
                return

            self.logger.info("--- PHOTO GROUPS ---")
            for cid, group in enumerate(clusters):
                self.logger.info(f"\nCluster {cid}")
                for img in group:
                    self.logger.info(f"   {img}")
            return clusters

        except Exception as e:
            self.logger.error(f"Unexpected error during run: {e}")