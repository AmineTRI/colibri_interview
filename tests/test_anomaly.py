from datetime import date

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import DateType, DoubleType, IntegerType, StructField, StructType

from colibri_pipeline.anomaly import detect_anomalies


def test_detect_anomalies_flags_outlier_turbine(daily_stats_df: DataFrame) -> None:
    anomalies = detect_anomalies(daily_stats_df, std_threshold=2.0)
    flagged = {row["turbine_id"] for row in anomalies.select("turbine_id").collect()}
    assert 15 in flagged


def test_detect_anomalies_does_not_flag_normal_turbines(daily_stats_df: DataFrame) -> None:
    anomalies = detect_anomalies(daily_stats_df, std_threshold=2.0)
    flagged = {row["turbine_id"] for row in anomalies.select("turbine_id").collect()}
    assert flagged.issubset({15})


def test_detect_anomalies_columns(daily_stats_df: DataFrame) -> None:
    anomalies = detect_anomalies(daily_stats_df)
    expected = {
        "date", "turbine_id", "turbine_mean_power",
        "fleet_mean_power", "fleet_std_power", "z_score",
    }
    assert expected.issubset(set(anomalies.columns))


def test_detect_anomalies_z_score_positive_for_high_outlier(daily_stats_df: DataFrame) -> None:
    anomalies = detect_anomalies(daily_stats_df, std_threshold=2.0)
    from pyspark.sql import functions as F

    row = anomalies.filter(F.col("turbine_id") == 15).first()
    assert row is not None
    assert row["z_score"] > 0


def test_detect_anomalies_no_anomalies_when_all_equal(spark: SparkSession) -> None:
    schema = StructType(
        [
            StructField("date", DateType()),
            StructField("turbine_id", IntegerType()),
            StructField("avg_power", DoubleType()),
            StructField("min_power", DoubleType()),
            StructField("max_power", DoubleType()),
            StructField("std_power", DoubleType()),
            StructField("reading_count", IntegerType()),
        ]
    )
    rows = [(date(2022, 3, 1), i, 3.0, 2.5, 3.5, 0.1, 24) for i in range(1, 6)]
    df = spark.createDataFrame(rows, schema)
    anomalies = detect_anomalies(df, std_threshold=2.0)
    assert anomalies.count() == 0


def test_detect_anomalies_respects_high_threshold(daily_stats_df: DataFrame) -> None:
    anomalies = detect_anomalies(daily_stats_df, std_threshold=100.0)
    assert anomalies.count() == 0


def test_detect_anomalies_single_turbine_no_crash(spark: SparkSession) -> None:
    schema = StructType(
        [
            StructField("date", DateType()),
            StructField("turbine_id", IntegerType()),
            StructField("avg_power", DoubleType()),
            StructField("min_power", DoubleType()),
            StructField("max_power", DoubleType()),
            StructField("std_power", DoubleType()),
            StructField("reading_count", IntegerType()),
        ]
    )
    df = spark.createDataFrame([(date(2022, 3, 1), 1, 3.0, 2.5, 3.5, 0.1, 24)], schema)
    result = detect_anomalies(df, std_threshold=2.0)
    assert result.count() == 0  # fleet_std = 0 → z_score = 0 → no anomaly
