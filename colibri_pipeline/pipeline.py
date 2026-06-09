import logging
from dataclasses import dataclass

from pyspark.sql import DataFrame, SparkSession

from colibri_pipeline import anomaly, cleaning, ingestion, statistics, storage
from colibri_pipeline.config import PipelineConfig

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    daily_stats: DataFrame
    anomalies: DataFrame


def run(spark: SparkSession, config: PipelineConfig) -> PipelineResult:
    logger.info("Pipeline started")

    raw = ingestion.load_all_csvs(spark, config.data_dir)

    # Cache cleaned because the IQR join inside cleaning is expensive and the
    # DataFrame gets consumed by three separate Delta writes below.
    cleaned = cleaning.clean(raw, outlier_iqr_multiplier=config.outlier_iqr_multiplier)
    cleaned.cache()

    # Cache daily_stats for the same reason — it feeds both save_daily_stats
    # and detect_anomalies/save_anomalies.
    daily_stats = statistics.compute_daily_stats(cleaned)
    daily_stats.cache()

    turbine_anomalies = anomaly.detect_anomalies(
        daily_stats, std_threshold=config.anomaly_std_threshold
    )

    storage.save_cleaned_readings(cleaned, config.table_path("cleaned_readings"))
    storage.save_daily_stats(daily_stats, config.table_path("turbine_daily_stats"))
    storage.save_anomalies(turbine_anomalies, config.table_path("turbine_anomalies"))

    cleaned.unpersist()
    daily_stats.unpersist()

    logger.info("Pipeline complete")
    return PipelineResult(daily_stats=daily_stats, anomalies=turbine_anomalies)
