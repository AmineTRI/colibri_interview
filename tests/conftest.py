from datetime import datetime
from pathlib import Path

import pytest
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StructField,
    StructType,
    TimestampType,
)


@pytest.fixture(scope="session")
def spark() -> SparkSession:
    """Session-scoped SparkSession with Delta Lake support for local tests."""
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder.master("local[2]")
        .appName("colibri-test")
        .config("spark.sql.shuffle.partitions", "2")
        # Explicitly set the Delta extensions — configure_spark_with_delta_pip
        # handles JAR resolution but the extension configs must be present in
        # the builder before getOrCreate() is called.
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )
    session = configure_spark_with_delta_pip(builder).getOrCreate()
    yield session
    session.stop()


@pytest.fixture()
def sample_df(spark: SparkSession) -> DataFrame:
    """Clean DataFrame: 2 turbines × 2 days × 24 hourly readings."""
    rows = []
    for day in ["2022-03-01", "2022-03-02"]:
        for hour in range(24):
            ts = datetime.strptime(f"{day} {hour:02d}:00:00", "%Y-%m-%d %H:%M:%S")
            rows.append((ts, 1, 12.0, 180.0, 3.0))
            rows.append((ts, 2, 11.0, 90.0, 2.8))

    schema = StructType(
        [
            StructField("timestamp", TimestampType()),
            StructField("turbine_id", IntegerType()),
            StructField("wind_speed", DoubleType()),
            StructField("wind_direction", DoubleType()),
            StructField("power_output", DoubleType()),
        ]
    )
    return spark.createDataFrame(rows, schema)


@pytest.fixture()
def dirty_df(spark: SparkSession) -> DataFrame:
    """Clean base rows extended with injected nulls, domain violations, and an outlier."""
    rows = []
    for day in ["2022-03-01", "2022-03-02"]:
        for hour in range(24):
            ts = datetime.strptime(f"{day} {hour:02d}:00:00", "%Y-%m-%d %H:%M:%S")
            rows.append((ts, 1, 12.0, 180.0, 3.0))
            rows.append((ts, 2, 11.0, 90.0, 2.8))

    schema = StructType(
        [
            StructField("timestamp", TimestampType()),
            StructField("turbine_id", IntegerType()),
            StructField("wind_speed", DoubleType()),
            StructField("wind_direction", DoubleType()),
            StructField("power_output", DoubleType()),
        ]
    )
    base = spark.createDataFrame(rows, schema)

    # Null power_output
    null_row = spark.createDataFrame(
        [(datetime(2022, 3, 3, 0, 0), 1, 12.0, 180.0, None)], schema
    )
    # Negative power (domain violation)
    neg_row = spark.createDataFrame(
        [(datetime(2022, 3, 3, 1, 0), 1, 12.0, 180.0, -5.0)], schema
    )
    # Zero wind speed (domain violation)
    zero_ws = spark.createDataFrame(
        [(datetime(2022, 3, 3, 2, 0), 2, 0.0, 90.0, 3.0)], schema
    )
    # Duplicate of first row in base
    dup_row = spark.createDataFrame(
        [(datetime(2022, 3, 1, 0, 0), 1, 12.0, 180.0, 3.0)], schema
    )
    # Power spike outlier
    spike = spark.createDataFrame(
        [(datetime(2022, 3, 3, 3, 0), 1, 12.0, 180.0, 999.0)], schema
    )

    return base.union(null_row).union(neg_row).union(zero_ws).union(dup_row).union(spike)


@pytest.fixture()
def tmp_csv_dir(tmp_path: Path, spark: SparkSession) -> Path:
    """Write sample data to a temp directory as two CSV files."""
    rows_t1 = [
        (f"2022-03-0{d+1} {h:02d}:00:00", 1, 12.0, 180, 3.0)
        for d in range(2)
        for h in range(24)
    ]
    rows_t2 = [
        (f"2022-03-0{d+1} {h:02d}:00:00", 2, 11.0, 90, 2.8)
        for d in range(2)
        for h in range(24)
    ]

    import csv

    for fname, rows in [("data_group_1.csv", rows_t1), ("data_group_2.csv", rows_t2)]:
        with open(tmp_path / fname, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "turbine_id", "wind_speed", "wind_direction", "power_output"])
            writer.writerows(rows)

    return tmp_path


@pytest.fixture()
def daily_stats_df(spark: SparkSession) -> DataFrame:
    """
    15-turbine single-day stats frame: 14 turbines at 3.0 MW (normal),
    turbine 15 at 10.0 MW (clear outlier with z > 2σ).
    """
    rows = [(f"2022-03-01", i, 3.0, 2.5, 3.5, 0.1, 24) for i in range(1, 15)]
    rows.append(("2022-03-01", 15, 10.0, 9.5, 10.5, 0.1, 24))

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
    from datetime import date as date_type

    typed_rows = [
        (date_type(2022, 3, int(r[0].split("-")[2])), r[1], r[2], r[3], r[4], r[5], r[6])
        for r in rows
    ]
    return spark.createDataFrame(typed_rows, schema)
