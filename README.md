# Wind Turbine Pipeline

A PySpark pipeline that processes raw turbine readings, cleans them up, and produces
daily statistics and anomaly reports. It writes everything to Delta tables so it can
run incrementally — re-running it against the same data just upserts and produces
the same result.

It's designed to run as a Databricks job. The wheel is small (~12 KB) because
pyspark and delta-spark are already on the cluster — they're not bundled in.

---

## What it does

Each turbine group comes in as a separate CSV file, appended daily. The pipeline:

1. **Ingests** all CSVs from a directory in one Spark read using an explicit schema.
2. **Cleans** the data — drops nulls, removes physically impossible readings,
   deduplicates, and removes per-turbine power output outliers using the IQR method.
3. **Computes daily stats** (min, max, avg, std, count) per turbine.
4. **Flags anomalies** — any turbine whose daily mean output is more than 2 standard
   deviations away from the fleet average on that day.
5. **Writes to Delta** — three tables, all merged so the run is idempotent.

### A few assumptions I made

- Each CSV file always contains the same group of turbines. No cross-file deduplication.
- Missing hours are left as gaps rather than imputed. You can spot them via `reading_count < 24`
  in the stats table.
- Outlier removal runs per-turbine so a turbine that consistently runs at a different
  baseline isn't unfairly flagged against the others.
- Anomaly detection works at the day level, not the reading level. The goal is to catch
  turbines that underperform or overperform over a full day, not transient blips.
- You need at least 3 turbines reporting on a given day for anomaly detection to be
  meaningful (a two-turbine z-score is always ~0.71 regardless of the gap between them —
  it's a property of two-point sample standard deviation, not a bug).

---

## Running on Databricks

Install the wheel on your cluster, then call `run()` from a notebook or Python task:

```python
from colibri_pipeline.config import PipelineConfig
from colibri_pipeline.pipeline import run

config = PipelineConfig(
    data_dir="dbfs:/mnt/raw/turbines",
    output_base_path="dbfs:/mnt/processed/turbines",
)

result = run(spark, config)
```

Both DBFS mounts (`dbfs:/mnt/...`) and Unity Catalog volumes (`/Volumes/catalog/schema/vol/...`)
work for `data_dir` and `output_base_path`.

The three Delta tables written under `output_base_path` can be registered as
catalog tables for querying in Databricks SQL:

```sql
CREATE TABLE IF NOT EXISTS my_catalog.turbines.cleaned_readings
USING DELTA LOCATION 'dbfs:/mnt/processed/turbines/cleaned_readings';
```

---

## Local development

You need Python 3.11+, Poetry, and Java 8 or 11.

```bash
poetry install        # installs pyspark + delta-spark via the dev group
poetry run pytest     # ~49 tests, ~60 s on a laptop
poetry build          # produces dist/colibri_pipeline-0.1.0-py3-none-any.whl
```

The first test run downloads the Delta Lake JARs from Maven (~30 MB) and caches
them at `~/.ivy2/`. It's slower once, fast after that.

---

## Project layout

```
colibri_pipeline/
├── config.py         PipelineConfig — paths and threshold knobs
├── spark_session.py  SparkSession factory (reuses the cluster session on Databricks)
├── ingestion.py      CSV loading
├── cleaning.py       nulls, domain checks, dedup, IQR outlier removal
├── statistics.py     daily aggregations per turbine
├── anomaly.py        cross-fleet z-score anomaly detection
├── storage.py        Delta merge/create helpers
├── pipeline.py       wires everything together
└── entrypoint.py     Databricks job entry point (reads config from env vars)

tests/
├── conftest.py          shared SparkSession and test fixtures
├── test_ingestion.py
├── test_cleaning.py
├── test_statistics.py
├── test_anomaly.py
├── test_pipeline.py
├── test_integration.py  end-to-end run against the real CSV data in resources/
└── resources/           the source CSV files used by the integration test
```

---

## CI/CD

The `.gitlab-ci.yml` in this repo defines a four-stage pipeline. A few
assumptions are baked in — swap out the publish stages if your setup differs:

- **GitLab CI/CD** — that's the CI platform this was written for. The stages
  (test → build → publish → deploy) map directly to any other CI system though.
  In GitHub Actions for instance, each stage would become a job in a workflow
  file under `.github/workflows/`, with `needs:` dependencies between them and
  secrets replacing the GitLab CI variables. The logic stays the same — only
  the syntax changes.
- **AWS S3** — where built wheels land so Databricks can pull them at job
  runtime. The bucket name comes from the `S3_WHEEL_BUCKET` CI variable.
- **JFrog Artifactory** — the internal PyPI registry. Teams can then depend
  on this package normally with `pip install colibri-pipeline`.

### Stages

**test** — spins up a `python:3.11-slim` container with Java installed
(PySpark needs a JVM), installs all dev dependencies, and runs pytest.
JUnit results are uploaded as a GitLab test report artifact.

**build** — runs `poetry build` and attaches the wheel as a job artifact.
Downstream publish jobs pull the wheel from here rather than rebuilding.

**publish:s3** — uses the `amazon/aws-cli` image to copy the wheel into
`s3://<S3_WHEEL_BUCKET>/wheels/<branch>/`. Each branch gets its own prefix
so feature branches don't overwrite main.

**publish:artifactory** — uses `twine` to push the wheel to the Artifactory
PyPI repository so it's pip-installable from the internal registry.

**deploy:databricks** — only runs when you set `DATABRICKS_DEPLOY=true` (a
GitLab CI variable). It installs the Databricks CLI, then runs
`databricks bundle deploy --target production` using the bundle defined in
`databricks/databricks.yml`. The wheel path gets passed in as a variable so
each deploy picks up the build from the current pipeline run.

### Required CI/CD variables

Set these in **GitLab → Settings → CI/CD → Variables**:

| Variable | Description |
|---|---|
| `AWS_ACCESS_KEY_ID` | AWS credentials for S3 upload |
| `AWS_SECRET_ACCESS_KEY` | |
| `AWS_DEFAULT_REGION` | e.g. `eu-west-1` |
| `S3_WHEEL_BUCKET` | Bucket name, e.g. `my-company-artifacts` |
| `ARTIFACTORY_URL` | e.g. `https://artifacts.my-company.com` |
| `ARTIFACTORY_REPO` | PyPI repo name in Artifactory |
| `ARTIFACTORY_USER` | Service account username |
| `ARTIFACTORY_PASSWORD` | Service account password/token |
| `DATABRICKS_HOST` | Workspace URL (for deploy stage) |
| `DATABRICKS_TOKEN` | PAT or service principal secret |
| `DATABRICKS_DEPLOY` | Set to `true` to trigger deployment |

### Databricks Asset Bundle

The `databricks/` directory contains the bundle definition:

- **`databricks.yml`** — the bundle config. Defines two targets (`development`
  and `production`), the job itself, its schedule, and the environment
  variables passed to the Spark job.
- **`job.json`** — the same job as a raw Jobs REST API payload. Useful if you
  want to create or update the job without the Databricks CLI — just POST it to
  `/api/2.1/jobs/create`.

The job runs daily at 02:00 UTC by default (configurable in `databricks.yml`).
It creates a fresh cluster per run using `m5d.xlarge` nodes in
`SPOT_WITH_FALLBACK` mode to keep costs down.

---

## Output tables

**`cleaned_readings`** — the cleaned time-series data, one row per turbine per hour.

**`turbine_daily_stats`** — one row per turbine per day with min, max, avg, std power
output and a reading count. Use the count to spot days with missing sensor data.

**`turbine_anomalies`** — one row per turbine-day where the turbine's daily mean was
more than 2σ from the fleet mean. Includes the z-score for ranking severity.
