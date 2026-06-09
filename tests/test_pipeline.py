from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from colibri_pipeline.config import PipelineConfig
from colibri_pipeline.pipeline import PipelineResult, run


def test_pipeline_returns_result(spark: SparkSession, tmp_csv_dir: Path, tmp_path: Path) -> None:
    config = PipelineConfig(
        data_dir=str(tmp_csv_dir),
        output_base_path=str(tmp_path / "delta"),
    )
    result = run(spark, config)
    assert isinstance(result, PipelineResult)


def test_pipeline_daily_stats_has_rows(spark: SparkSession, tmp_csv_dir: Path, tmp_path: Path) -> None:
    config = PipelineConfig(
        data_dir=str(tmp_csv_dir),
        output_base_path=str(tmp_path / "delta"),
    )
    result = run(spark, config)
    assert result.daily_stats.count() > 0


def test_pipeline_creates_delta_tables(spark: SparkSession, tmp_csv_dir: Path, tmp_path: Path) -> None:
    from delta.tables import DeltaTable

    output = str(tmp_path / "delta")
    config = PipelineConfig(data_dir=str(tmp_csv_dir), output_base_path=output)
    run(spark, config)

    assert DeltaTable.isDeltaTable(spark, f"{output}/cleaned_readings")
    assert DeltaTable.isDeltaTable(spark, f"{output}/turbine_daily_stats")
    assert DeltaTable.isDeltaTable(spark, f"{output}/turbine_anomalies")


def test_pipeline_cleaned_readings_row_count(spark: SparkSession, tmp_csv_dir: Path, tmp_path: Path) -> None:
    config = PipelineConfig(
        data_dir=str(tmp_csv_dir),
        output_base_path=str(tmp_path / "delta"),
    )
    run(spark, config)
    delta_count = spark.read.format("delta").load(config.table_path("cleaned_readings")).count()
    assert delta_count > 0


def test_pipeline_idempotent(spark: SparkSession, tmp_csv_dir: Path, tmp_path: Path) -> None:
    """Running the pipeline twice must not duplicate rows in Delta tables."""
    config = PipelineConfig(
        data_dir=str(tmp_csv_dir),
        output_base_path=str(tmp_path / "delta"),
    )
    run(spark, config)
    run(spark, config)

    count_after_two_runs = (
        spark.read.format("delta").load(config.table_path("cleaned_readings")).count()
    )
    # If upsert is correct the count must equal a single run's count
    run(spark, config)
    count_after_three_runs = (
        spark.read.format("delta").load(config.table_path("cleaned_readings")).count()
    )
    assert count_after_two_runs == count_after_three_runs


def test_pipeline_invalid_data_dir_raises() -> None:
    with pytest.raises(ValueError, match="data_dir does not exist"):
        PipelineConfig(data_dir="/nonexistent/path", output_base_path="/tmp/out")
