# main.py
from models.similarity_clustering import PhotoClusterer
from utils.logger import get_logger

def main():
    logger = get_logger("Main")
    logger.info("Starting PhotoRanker pipeline...")

    # Initialize clusterer with config.yaml
    clusterer = PhotoClusterer(config_path="config/config.yaml")

    # Run clustering
    clusterer.run()

    logger.info("PhotoRanker pipeline finished successfully.")


if __name__ == "__main__":
    main()