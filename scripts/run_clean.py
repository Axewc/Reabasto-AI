import json

from reabasto.config import Settings, load_assumptions
from reabasto.ingest.clean import run_clean

a = load_assumptions()
data = Settings().data_dir
summary = run_clean(
    slice_path=data / "interim/train_slice.parquet",
    items_csv=data / "csv/items.csv",
    stores_csv=data / "csv/stores.csv",
    out_dir=data / "clean",
    train_start=a.split.train_start,
    train_end=a.split.train_end,
    sim_end=a.split.sim_end,
    families=["GROCERY I", "DAIRY"],
)
print(json.dumps(summary, indent=2))
