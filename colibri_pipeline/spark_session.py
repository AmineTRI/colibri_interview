from pyspark.sql import SparkSession


def get_or_create_spark(app_name: str = "ColibriPipeline") -> SparkSession:
    # On Databricks getActiveSession() returns the cluster session which already
    # has Delta configured, so we just reuse it.  Locally we spin up a new one
    # and wire in Delta via configure_spark_with_delta_pip.
    active = SparkSession.getActiveSession()
    if active is not None:
        return active

    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        # configure_spark_with_delta_pip handles JAR resolution but these two
        # configs need to be in the builder before getOrCreate() is called.
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()
