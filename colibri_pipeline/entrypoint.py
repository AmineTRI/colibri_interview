import logging
import os
import sys

from colibri_pipeline.config import PipelineConfig
from colibri_pipeline.pipeline import run
from colibri_pipeline.spark_session import get_or_create_spark


def main() -> None:
    """
    Entry point for the Databricks job.

    Configuration comes from environment variables set in the job's
    spark_env_vars block — no command-line parsing needed.
    TURBINE_DATA_DIR and TURBINE_OUTPUT_PATH are required; the rest fall
    back to sensible defaults if not provided.
    """
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    config = PipelineConfig(
        data_dir=os.environ["TURBINE_DATA_DIR"],
        output_base_path=os.environ["TURBINE_OUTPUT_PATH"],
        outlier_iqr_multiplier=float(os.getenv("TURBINE_OUTLIER_MULTIPLIER", "1.5")),
        anomaly_std_threshold=float(os.getenv("TURBINE_ANOMALY_THRESHOLD", "2.0")),
    )

    spark = get_or_create_spark()
    run(spark, config)
