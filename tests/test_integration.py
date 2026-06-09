# End-to-end test using the actual source files from tests/resources/.
# 3 CSV files, 5 turbines each (IDs 1–15), one month of hourly readings.
# The idea is to catch anything the unit tests can't — wrong column names,
# type mismatches, IQR edge cases on real distributions, that sort of thing.

from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from colibri_pipeline.config import PipelineConfig
from colibri_pipeline.pipeline import run

RESOURCES = Path(__file__).parent / "resources"
EXPECTED_TURBINES = set(range(1, 16))  # IDs 1–15, five per CSV file
EXPECTED_DAYS = 31                     # March 2022
EXPECTED_RAW_ROWS = 15 * 744          # 11 160 rows before any cleaning


@pytest.fixture(scope="module")
def pipeline_result(spark: SparkSession, tmp_path_factory):
    # module-scoped so the pipeline only runs once — it takes a few seconds
    # and there's no point paying that cost for every read-only assertion.
    output = str(tmp_path_factory.mktemp("integration_delta"))
    config = PipelineConfig(
        data_dir=str(RESOURCES),
        output_base_path=output,
    )
    return run(spark, config), config


# -- did everything get loaded? ------------------------------------------------

def test_all_turbines_present(pipeline_result):
    result, _ = pipeline_result
    turbine_ids = {
        row["turbine_id"]
        for row in result.daily_stats.select("turbine_id").distinct().collect()
    }
    assert turbine_ids == EXPECTED_TURBINES


def test_all_days_present(pipeline_result):
    result, _ = pipeline_result
    dates = {
        row["date"]
        for row in result.daily_stats.select("date").distinct().collect()
    }
    assert len(dates) == EXPECTED_DAYS


# -- cleaned readings ---------------------------------------------------------

def test_cleaned_readings_written(pipeline_result):
    result, config = pipeline_result
    from delta.tables import DeltaTable
    from pyspark.sql import SparkSession as _S
    spark = _S.getActiveSession()
    assert DeltaTable.isDeltaTable(spark, config.table_path("cleaned_readings"))


def test_cleaned_readings_row_count(pipeline_result):
    # Real data is fairly clean, so we'd expect the vast majority to survive.
    # 90 % is a generous floor — if it drops below that something is wrong.
    result, config = pipeline_result
    from pyspark.sql import SparkSession as _S
    spark = _S.getActiveSession()
    cleaned_count = spark.read.format("delta").load(config.table_path("cleaned_readings")).count()
    assert cleaned_count >= EXPECTED_RAW_ROWS * 0.9


def test_cleaned_readings_no_nulls(pipeline_result):
    result, config = pipeline_result
    from pyspark.sql import SparkSession as _S
    spark = _S.getActiveSession()
    df = spark.read.format("delta").load(config.table_path("cleaned_readings"))
    for col in ("timestamp", "turbine_id", "wind_speed", "wind_direction", "power_output"):
        null_count = df.filter(df[col].isNull()).count()
        assert null_count == 0, f"unexpected nulls in column '{col}'"


def test_cleaned_readings_positive_values(pipeline_result):
    # Zero or negative wind speed is physically nonsensical — cleaning should
    # have dropped those rows.
    result, config = pipeline_result
    from pyspark.sql import SparkSession as _S
    import pyspark.sql.functions as F
    spark = _S.getActiveSession()
    df = spark.read.format("delta").load(config.table_path("cleaned_readings"))
    bad = df.filter((F.col("wind_speed") <= 0) | (F.col("power_output") < 0)).count()
    assert bad == 0


# -- daily stats --------------------------------------------------------------

def test_daily_stats_written(pipeline_result):
    result, config = pipeline_result
    from delta.tables import DeltaTable
    from pyspark.sql import SparkSession as _S
    spark = _S.getActiveSession()
    assert DeltaTable.isDeltaTable(spark, config.table_path("turbine_daily_stats"))


def test_daily_stats_row_count(pipeline_result):
    # 15 turbines × 31 days = 465 expected rows.
    result, _ = pipeline_result
    count = result.daily_stats.count()
    assert count == len(EXPECTED_TURBINES) * EXPECTED_DAYS


def test_daily_stats_reading_count_mostly_complete(pipeline_result):
    # Each turbine-day should normally have 24 readings. We tolerate up to
    # 5 % incomplete days to account for any IQR-removed edge hours.
    result, _ = pipeline_result
    import pyspark.sql.functions as F
    incomplete = result.daily_stats.filter(F.col("reading_count") < 24).count()
    total = result.daily_stats.count()
    assert incomplete / total <= 0.05


def test_daily_stats_min_lte_max(pipeline_result):
    result, _ = pipeline_result
    import pyspark.sql.functions as F
    bad = result.daily_stats.filter(F.col("min_power") > F.col("max_power")).count()
    assert bad == 0


def test_daily_stats_avg_in_range(pipeline_result):
    result, _ = pipeline_result
    import pyspark.sql.functions as F
    bad = result.daily_stats.filter(
        (F.col("avg_power") < F.col("min_power")) |
        (F.col("avg_power") > F.col("max_power"))
    ).count()
    assert bad == 0


# -- anomalies ----------------------------------------------------------------

def test_anomalies_written(pipeline_result):
    result, config = pipeline_result
    from delta.tables import DeltaTable
    from pyspark.sql import SparkSession as _S
    spark = _S.getActiveSession()
    assert DeltaTable.isDeltaTable(spark, config.table_path("turbine_anomalies"))


def test_anomalies_z_score_above_threshold(pipeline_result):
    # Nothing should sneak into the anomaly table below the 2σ cutoff.
    result, _ = pipeline_result
    import pyspark.sql.functions as F
    below_threshold = result.anomalies.filter(F.abs(F.col("z_score")) <= 2.0).count()
    assert below_threshold == 0


def test_anomalies_only_known_turbines(pipeline_result):
    result, _ = pipeline_result
    turbine_ids = {
        row["turbine_id"]
        for row in result.anomalies.select("turbine_id").distinct().collect()
    }
    assert turbine_ids.issubset(EXPECTED_TURBINES)


# -- idempotency --------------------------------------------------------------

def test_pipeline_idempotent_on_real_data(spark: SparkSession, tmp_path):
    # Re-running with the same input should produce the same row count, not
    # double it — this is the main thing Delta merge needs to guarantee.
    config = PipelineConfig(
        data_dir=str(RESOURCES),
        output_base_path=str(tmp_path / "delta"),
    )
    run(spark, config)
    count_first = spark.read.format("delta").load(config.table_path("cleaned_readings")).count()

    run(spark, config)
    count_second = spark.read.format("delta").load(config.table_path("cleaned_readings")).count()

    assert count_first == count_second
