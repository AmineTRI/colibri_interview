from datetime import datetime

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType, TimestampType

from colibri_pipeline.statistics import compute_daily_stats


def test_compute_daily_stats_columns(sample_df: DataFrame) -> None:
    stats = compute_daily_stats(sample_df)
    expected = {"date", "turbine_id", "min_power", "max_power", "avg_power", "std_power", "reading_count"}
    assert expected.issubset(set(stats.columns))


def test_compute_daily_stats_row_count(sample_df: DataFrame) -> None:
    # 2 turbines × 2 days = 4 rows
    stats = compute_daily_stats(sample_df)
    assert stats.count() == 4


def test_compute_daily_stats_min_le_max(sample_df: DataFrame) -> None:
    from pyspark.sql import functions as F

    stats = compute_daily_stats(sample_df)
    invalid = stats.filter(F.col("min_power") > F.col("max_power")).count()
    assert invalid == 0


def test_compute_daily_stats_reading_count(sample_df: DataFrame) -> None:
    from pyspark.sql import functions as F

    stats = compute_daily_stats(sample_df)
    not_24 = stats.filter(F.col("reading_count") != 24).count()
    assert not_24 == 0


def test_compute_daily_stats_correct_avg(sample_df: DataFrame) -> None:
    from pyspark.sql import functions as F

    stats = compute_daily_stats(sample_df)
    row = (
        stats.filter((F.col("turbine_id") == 1) & (F.col("date").cast("string") == "2022-03-01"))
        .select("avg_power")
        .first()
    )
    assert row is not None
    assert abs(row["avg_power"] - 3.0) < 1e-6


def test_compute_daily_stats_single_reading_std_is_zero(spark: SparkSession) -> None:
    schema = StructType(
        [
            StructField("timestamp", TimestampType()),
            StructField("turbine_id", IntegerType()),
            StructField("wind_speed", DoubleType()),
            StructField("wind_direction", DoubleType()),
            StructField("power_output", DoubleType()),
        ]
    )
    df = spark.createDataFrame([(datetime(2022, 3, 1, 0, 0), 1, 10.0, 180.0, 3.0)], schema)
    stats = compute_daily_stats(df)
    row = stats.first()
    assert row["std_power"] == 0.0
