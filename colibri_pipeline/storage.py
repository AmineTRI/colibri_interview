import logging

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession

logger = logging.getLogger(__name__)


def _merge_or_create(df: DataFrame, path: str, merge_keys: list[str]) -> None:
    """
    Write df to a Delta table at path, upserting if the table already exists.

    This makes the pipeline safe to re-run — whether we're doing an initial
    load or catching up after adding new CSV data, we never end up with
    duplicate rows.
    """
    spark: SparkSession = df.sparkSession

    if DeltaTable.isDeltaTable(spark, path):
        condition = " AND ".join(f"t.{k} = u.{k}" for k in merge_keys)
        DeltaTable.forPath(spark, path).alias("t").merge(
            df.alias("u"), condition
        ).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()
    else:
        df.write.format("delta").mode("overwrite").save(path)


def save_cleaned_readings(df: DataFrame, path: str) -> None:
    cols = ["timestamp", "turbine_id", "wind_speed", "wind_direction", "power_output"]
    _merge_or_create(df.select(cols), path, merge_keys=["timestamp", "turbine_id"])
    logger.info("Saved cleaned_readings → %s", path)


def save_daily_stats(df: DataFrame, path: str) -> None:
    cols = ["date", "turbine_id", "min_power", "max_power", "avg_power", "std_power", "reading_count"]
    _merge_or_create(df.select(cols), path, merge_keys=["date", "turbine_id"])
    logger.info("Saved turbine_daily_stats → %s", path)


def save_anomalies(df: DataFrame, path: str) -> None:
    cols = ["date", "turbine_id", "turbine_mean_power", "fleet_mean_power", "fleet_std_power", "z_score"]
    _merge_or_create(df.select(cols), path, merge_keys=["date", "turbine_id"])
    logger.info("Saved turbine_anomalies → %s", path)
