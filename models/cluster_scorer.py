import pandas as pd
from pathlib import Path
from typing import List

from utils.config_loader import load_config
from utils.logger import get_logger
from models.saliency import SaliencyScorer
from models.aesthetic import AestheticScorer
from models.confidence import ConfidenceScorer


class ClusterScorer:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.logger = get_logger(self.__class__.__name__)

        try:
            # --- Load config ---
            self.config = load_config(config_path)
            self.photo_dir = Path(self.config.paths.photo_dir)

            # --- Initialize scorers ---
            self.logger.info("Initializing scorers...")
            self.saliency_scorer = SaliencyScorer(config_path=config_path)
            self.aesthetics_scorer = AestheticScorer(config_path=config_path)
            self.confidence_scorer = ConfidenceScorer(config_path=config_path)
            self.logger.info("ClusterScorer initialized successfully.")

        except Exception as e:
            self.logger.error(f"Failed to initialize ClusterScorer: {e}")
            raise

    # --- MAIN API ---
    def score_clusters(self, clusters: List[List[str]]) -> pd.DataFrame:
        """
        Score all images inside clusters and return a DataFrame.

        Args:
            clusters (List[List[str]]): Output from PhotoClusterer

        Returns:
            pd.DataFrame: Columns: cluster_id, photo_name, saliency, aesthetic, confidence
        """
        try:
            self.logger.info("Scoring clusters...")
            rows = []

            for cluster_id, cluster in enumerate(clusters):
                self.logger.info(f"Processing cluster {cluster_id} ({len(cluster)} images)")

                for img_name in cluster:
                    path = self.photo_dir / img_name

                    try:
                        # --- Compute saliency ---
                        saliency = self.saliency_scorer.score_image(path)

                        # --- Compute aesthetics---
                        aesthetics = self.aesthetics_scorer.score_image(path)

                        confidence = self.confidence_scorer.score_image(path)

                        if saliency is None or aesthetics is None or confidence is None:
                            self.logger.warning(f"Skipping {img_name} due to missing scores")
                            continue

                        rows.append({
                            "cluster_id": cluster_id,
                            "photo_name": img_name,
                            "saliency": saliency,
                            "aesthetic": aesthetics,
                            "confidence": confidence,
                        })

                    except Exception as e:
                        self.logger.error(f"Error processing {img_name}: {e}")
                        continue

            if not rows:
                self.logger.warning("No scores were generated.")
                return pd.DataFrame()

            df = pd.DataFrame(rows)
            self.logger.info("Scoring completed successfully.")
            self.logger.info(f"Generated DataFrame with {len(df)} rows.")
            return df

        except Exception as e:
            self.logger.error(f"Error during cluster scoring: {e}")
            return pd.DataFrame()