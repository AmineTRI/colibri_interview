from datetime import datetime

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType, TimestampType

from colibri_pipeline.cleaning import (
    clean,
    drop_duplicate_readings,
    drop_invalid_domain,
    drop_nulls,
    remove_outliers_iqr,
)


def test_drop_nulls_removes_null_power(dirty_df: DataFrame) -> None:
    result = drop_nulls(dirty_df)
    null_count = result.filter(result["power_output"].isNull()).count()
    assert null_count == 0


def test_drop_invalid_domain_removes_negative_power(dirty_df: DataFrame) -> None:
    cleaned = drop_nulls(dirty_df)
    result = drop_invalid_domain(cleaned)
    assert result.filter(result["power_output"] < 0).count() == 0


def test_drop_invalid_domain_removes_zero_wind_speed(dirty_df: DataFrame) -> None:
    cleaned = drop_nulls(dirty_df)
    result = drop_invalid_domain(cleaned)
    assert result.filter(result["wind_speed"] <= 0).count() == 0


def test_drop_duplicates_no_duplicate_keys(dirty_df: DataFrame) -> None:
    cleaned = drop_nulls(dirty_df)
    cleaned = drop_invalid_domain(cleaned)
    result = drop_duplicate_readings(cleaned)
    total = result.count()
    distinct = result.dropDuplicates(["timestamp", "turbine_id"]).count()
    assert total == distinct


def test_remove_outliers_iqr_removes_spike(spark: SparkSession, sample_df: DataFrame) -> None:
    schema = sample_df.schema
    spike = spark.createDataFrame(
        [(datetime(2022, 3, 1, 0, 0), 1, 12.0, 180.0, 999.0)], schema
    )
    df_with_spike = sample_df.union(spike)
    result = remove_outliers_iqr(df_with_spike, multiplier=1.5)
    assert result.filter(result["power_output"] > 100).count() == 0


def test_remove_outliers_iqr_preserves_clean_data(sample_df: DataFrame) -> None:
    before = sample_df.count()
    result = remove_outliers_iqr(sample_df, multiplier=1.5)
    assert result.count() >= int(before * 0.95)


def test_clean_removes_all_dirty_rows(dirty_df: DataFrame) -> None:
    result = clean(dirty_df)
    assert result.filter(result["power_output"].isNull()).count() == 0
    assert result.filter(result["power_output"] < 0).count() == 0
    assert result.filter(result["wind_speed"] <= 0).count() == 0


def test_clean_produces_no_duplicates(dirty_df: DataFrame) -> None:
    result = clean(dirty_df)
    total = result.count()
    distinct = result.dropDuplicates(["timestamp", "turbine_id"]).count()
    assert total == distinct


def test_clean_reduces_row_count(dirty_df: DataFrame) -> None:
    dirty_count = dirty_df.count()
    result = clean(dirty_df)
    assert result.count() < dirty_count
