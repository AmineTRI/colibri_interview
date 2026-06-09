from dataclasses import dataclass
from pathlib import Path


@dataclass
class PipelineConfig:
    data_dir: str          # where the turbine CSVs live (local path or Spark path)
    output_base_path: str  # Delta tables are written under this root
    outlier_iqr_multiplier: float = 1.5  # how aggressively to trim per-turbine outliers
    anomaly_std_threshold: float = 2.0   # how many σ from the fleet mean triggers a flag

    def __post_init__(self) -> None:
        # Cloud and UC Volume paths are resolved by Spark — only validate if it
        # looks like a local filesystem path.
        remote_prefixes = (
            "dbfs:", "abfss:", "s3:", "s3a:", "gs:", "wasbs:",
            "/Volumes/",  # Unity Catalog FUSE mount
        )
        if not any(self.data_dir.startswith(p) for p in remote_prefixes):
            if not Path(self.data_dir).is_dir():
                raise ValueError(f"data_dir does not exist: {self.data_dir}")

    def table_path(self, name: str) -> str:
        return f"{self.output_base_path.rstrip('/')}/{name}"
