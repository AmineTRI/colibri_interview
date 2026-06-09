import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)


def compute_daily_stats(df: DataFrame) -> DataFrame:
    """
    Roll up cleaned readings into one row per turbine per day.

    Spark returns null for stddev on a single-row group, so we fill
    those with 0 rather than let nulls propagate into the anomaly check.
    reading_count < 24 means the sensor missed some hours that day.
    """
    daily = df.withColumn("date", F.to_date("timestamp"))

    stats = daily.groupBy("date", "turbine_id").agg(
        F.min("power_output").alias("min_power"),
        F.max("power_output").alias("max_power"),
        F.avg("power_output").alias("avg_power"),
        F.stddev_samp("power_output").alias("std_power"),
        F.count("power_output").alias("reading_count"),
    )

    stats = stats.fillna({"std_power": 0.0})
    logger.info("Daily statistics computed")
    return stats
