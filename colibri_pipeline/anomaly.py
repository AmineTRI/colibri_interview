import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

logger = logging.getLogger(__name__)


def detect_anomalies(daily_stats: DataFrame, std_threshold: float = 2.0) -> DataFrame:
    """
    Flag turbines whose daily mean power output is unusually far from the rest
    of the fleet on the same day.

    For each day we compute the fleet mean and std across all turbines, then
    flag anything where |turbine_mean - fleet_mean| > std_threshold * fleet_std.

    A couple of edge cases worth knowing about:
    - If only one turbine reports on a given day, fleet_std is null/0 and
      nothing gets flagged — there's nothing to compare against.
    - With exactly two turbines the z-score is mathematically capped at ~0.71
      regardless of how different they are, so you need at least three turbines
      on a day for this to catch anything.
    """
    window = Window.partitionBy("date")

    df = daily_stats.withColumn(
        "fleet_mean_power", F.avg("avg_power").over(window)
    ).withColumn(
        "fleet_std_power",
        F.coalesce(F.stddev_samp("avg_power").over(window), F.lit(0.0)),
    )

    df = df.withColumn(
        "z_score",
        F.when(F.col("fleet_std_power") == 0, F.lit(0.0)).otherwise(
            (F.col("avg_power") - F.col("fleet_mean_power")) / F.col("fleet_std_power")
        ),
    )

    anomalies = df.filter(F.abs(F.col("z_score")) > std_threshold)

    logger.info("Anomaly detection complete (threshold=%.1f σ)", std_threshold)

    return anomalies.select(
        "date",
        "turbine_id",
        F.col("avg_power").alias("turbine_mean_power"),
        "fleet_mean_power",
        "fleet_std_power",
        "z_score",
    )
