import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StructField,
    StructType,
    TimestampType,
)

logger = logging.getLogger(__name__)

# Defining the schema upfront avoids the full CSV scan that inferSchema does
# and makes the expected shape explicit at the ingestion boundary.
READING_SCHEMA = StructType(
    [
        StructField("timestamp", TimestampType(), nullable=True),
        StructField("turbine_id", IntegerType(), nullable=True),
        StructField("wind_speed", DoubleType(), nullable=True),
        StructField("wind_direction", DoubleType(), nullable=True),
        StructField("power_output", DoubleType(), nullable=True),
    ]
)


def load_all_csvs(spark: SparkSession, data_dir: str) -> DataFrame:
    """Read every CSV file in data_dir into one DataFrame."""
    df = spark.read.csv(
        data_dir,
        schema=READING_SCHEMA,
        header=True,
        timestampFormat="yyyy-MM-dd HH:mm:ss",
    )
    logger.info("Ingested data from %s", data_dir)
    return df
