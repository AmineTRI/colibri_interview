from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from colibri_pipeline.ingestion import READING_SCHEMA, load_all_csvs


def test_load_all_csvs_returns_dataframe(spark: SparkSession, tmp_csv_dir: Path) -> None:
    df = load_all_csvs(spark, str(tmp_csv_dir))
    assert df is not None
    assert df.count() > 0


def test_load_all_csvs_has_expected_columns(spark: SparkSession, tmp_csv_dir: Path) -> None:
    df = load_all_csvs(spark, str(tmp_csv_dir))
    expected = {"timestamp", "turbine_id", "wind_speed", "wind_direction", "power_output"}
    assert expected.issubset(set(df.columns))


def test_load_all_csvs_combines_multiple_files(spark: SparkSession, tmp_csv_dir: Path) -> None:
    df = load_all_csvs(spark, str(tmp_csv_dir))
    turbines = {row["turbine_id"] for row in df.select("turbine_id").distinct().collect()}
    assert turbines == {1, 2}


def test_load_all_csvs_timestamp_type(spark: SparkSession, tmp_csv_dir: Path) -> None:
    df = load_all_csvs(spark, str(tmp_csv_dir))
    from pyspark.sql.types import TimestampType

    ts_field = next(f for f in df.schema.fields if f.name == "timestamp")
    assert isinstance(ts_field.dataType, TimestampType)


def test_load_all_csvs_turbine_id_integer(spark: SparkSession, tmp_csv_dir: Path) -> None:
    df = load_all_csvs(spark, str(tmp_csv_dir))
    from pyspark.sql.types import IntegerType

    field = next(f for f in df.schema.fields if f.name == "turbine_id")
    assert isinstance(field.dataType, IntegerType)


def test_load_all_csvs_row_count(spark: SparkSession, tmp_csv_dir: Path) -> None:
    # 2 turbines × 2 days × 24 hours
    df = load_all_csvs(spark, str(tmp_csv_dir))
    assert df.count() == 2 * 2 * 24
