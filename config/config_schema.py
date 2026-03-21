from pydantic import BaseModel, Field, model_validator
from pathlib import Path

# --- Paths ---
class PathsConfig(BaseModel):
    photo_dir: Path
    saliency_output_dir: Path = Path("data/saliency")
    logs_dir: Path = Path("logs")
    output_dir: Path = Path("data/cluster_scores.csv")


# --- Clustering ---
class ClusteringConfig(BaseModel):
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    neighbors: int = Field(default=5, gt=0)
    min_cluster_size: int = Field(default=1, gt=0)


# --- Model ---
class ModelConfig(BaseModel):
    device: str = "cuda"
    clip_model_name: str = "ViT-L/14"
    aesthetic_weights: Path = Path("models/aesthetic.pth")


# --- Scoring Weights ---
class ScoringWeights(BaseModel):
    aesthetic: float = 0.5
    saliency: float = 0.3
    confidence: float = 0.2
    sharpness: float = 0.0

    @model_validator(mode="after")
    def check_sum(cls, values):
        total = (
            values.aesthetic +
            values.saliency +
            values.confidence +
            values.sharpness
        )
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Scoring weights must sum to 1, got {total}")
        return values


# --- Scoring ---
class ScoringConfig(BaseModel):
    weights: ScoringWeights
    enable_aesthetic: bool = True
    enable_saliency: bool = True
    enable_confidence: bool = True


# --- App Config ---
class AppConfig(BaseModel):
    paths: PathsConfig
    clustering: ClusteringConfig = ClusteringConfig()
    model: ModelConfig = ModelConfig()
    saliency: dict = {"input_size": 224}  # optional
    scoring: ScoringConfig