import yaml
from pathlib import Path

from config.config_schema import AppConfig  # adjust import to your structure


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML file: {e}")

    if data is None:
        raise ValueError(f"Empty YAML config: {path}")

    try:
        return AppConfig(**data)
    except Exception as e:
        raise ValueError(f"Invalid configuration: {e}")