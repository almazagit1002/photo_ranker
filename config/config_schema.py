from pydantic import BaseModel, Field
from pydantic import model_validator

from pathlib import Path
from typing import Optional


class PathsConfig(BaseModel):
    photo_dir: Path


class ClusteringConfig(BaseModel):
    similarity_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    neighbors: int = Field(default=10, gt=0)


class ModelConfig(BaseModel):
    device: str = "cuda"

class ScoringWeights(BaseModel):
    aesthetic: float = 0.4
    saliency: float = 0.3
    confidence: float = 0.2
    sharpness: float = 0.1

    @model_validator(mode="after")
    def check_sum(self):
        total = (
            self.aesthetic +
            self.saliency +
            self.confidence +
            self.sharpness
        )
        if abs(total - 1.0) > 0.01:
            raise ValueError("Scoring weights must sum to 1")
        return self

class ScoringConfig(BaseModel):
    weights: ScoringWeights


class AppConfig(BaseModel):
    paths: PathsConfig
    clustering: ClusteringConfig = ClusteringConfig()
    model: ModelConfig = ModelConfig()
    scoring: ScoringConfig


