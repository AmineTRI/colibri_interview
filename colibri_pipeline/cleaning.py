import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)

_CORE_COLS = ["timestamp", "turbine_id", "wind_speed", "wind_direction", "power_output"]


def drop_nulls(df: DataFrame) -> DataFrame:
    return df.dropna(subset=_CORE_COLS)


def drop_invalid_domain(df: DataFrame) -> DataFrame:
    """Drop readings that are physically impossible."""
    return df.filter(
        (F.col("power_output") >= 0)
        & (F.col("wind_speed") > 0)
        & (F.col("wind_direction") >= 0)
        & (F.col("wind_direction") <= 360)
    )


def drop_duplicate_readings(df: DataFrame) -> DataFrame:
    return df.dropDuplicates(["timestamp", "turbine_id"])


def remove_outliers_iqr(df: DataFrame, multiplier: float = 1.5) -> DataFrame:
    """
    Drop power_output outliers using per-turbine IQR fences.

    Each turbine gets its own Q1/Q3 so a turbine that consistently runs
    hot or cold isn't penalised against the rest of the fleet.
    Any reading outside [Q1 - multiplier*IQR, Q3 + multiplier*IQR] is removed.
    """
    fences = df.groupBy("turbine_id").agg(
        F.percentile_approx("power_output", 0.25).alias("q1"),
        F.percentile_approx("power_output", 0.75).alias("q3"),
    )
    fences = (
        fences.withColumn("iqr", F.col("q3") - F.col("q1"))
        .withColumn("lo", F.col("q1") - multiplier * F.col("iqr"))
        .withColumn("hi", F.col("q3") + multiplier * F.col("iqr"))
    )

    df = df.join(fences.select("turbine_id", "lo", "hi"), on="turbine_id", how="left")
    df = df.filter(
        (F.col("power_output") >= F.col("lo")) & (F.col("power_output") <= F.col("hi"))
    )
    return df.drop("lo", "hi")


def clean(df: DataFrame, outlier_iqr_multiplier: float = 1.5) -> DataFrame:
    df = drop_nulls(df)
    df = drop_invalid_domain(df)
    df = drop_duplicate_readings(df)
    df = remove_outliers_iqr(df, multiplier=outlier_iqr_multiplier)
    logger.info("Cleaning complete")
    return df
