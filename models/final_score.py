import pandas as pd
from pathlib import Path
from utils.config_loader import load_config
from utils.logger import get_logger
from sklearn.preprocessing import MinMaxScaler


class FinalScorer:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.logger = get_logger(self.__class__.__name__)
        try:
            self.config = load_config(config_path)
            self.weights = self.config.scoring.weights
            self.output_path = Path(self.config.paths.output_dir)
            self.logger.info(
                f"FinalScorer initialized with weights: "
                f"aesthetic={self.weights.aesthetic}, "
                f"saliency={self.weights.saliency}, "
                f"confidence={self.weights.confidence}"
            )
        except Exception as e:
            self.logger.error(f"Failed to initialize FinalScorer: {e}")
            raise

    def compute_final_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            if df.empty:
                self.logger.warning("Input DataFrame is empty. Nothing to score.")
                return df

            metrics = ["saliency", "aesthetic", "confidence"]
            for m in metrics:
                if m not in df.columns:
                    self.logger.warning(f"Metric {m} not found in DataFrame. Filling with 0.")
                    df[m] = 0.0

            # Normalize metrics
            scaler = MinMaxScaler()
            df_norm = df.copy()
            df_norm[metrics] = scaler.fit_transform(df[metrics])

            # Compute weighted final score
            df_norm["final_score"] = (
                df_norm["saliency"] * self.weights.saliency +
                df_norm["aesthetic"] * self.weights.aesthetic +
                df_norm["confidence"] * self.weights.confidence
            )

            df_norm = df_norm.sort_values(["cluster_id", "final_score"], ascending=[True, False])

            # Save
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            df_norm.to_csv(self.output_path, index=False)
            self.logger.info(f"Saved final scored DataFrame to {self.output_path}")

            return df_norm

        except Exception as e:
            self.logger.error(f"Error computing final scores: {e}")
            return df