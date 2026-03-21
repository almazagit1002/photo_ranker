from models.similarity_clustering import PhotoClusterer
from models.cluster_scorer import ClusterScorer
from models.final_score import FinalScorer
from utils.logger import get_logger


def main():
    logger = get_logger("Main")
    logger.info("Starting PhotoRanker pipeline...")

    # --- Step 1: Clustering ---
    clusterer = PhotoClusterer(config_path="config/config.yaml")
    clusters = clusterer.run()

    if not clusters:
        logger.warning("No clusters found. Exiting.")
        return

    # --- Step 2: Scoring ---
    scorer = ClusterScorer(config_path="config/config.yaml")
    df_cluster_scores = scorer.score_clusters(clusters)

    # --- Compute final scores ---
    final_scorer = FinalScorer(config_path="config/config.yaml")
    df_final_scores = final_scorer.compute_final_scores(df_cluster_scores)

    print(df_final_scores.head())


    logger.info("PhotoRanker pipeline finished successfully.")


if __name__ == "__main__":
    main()