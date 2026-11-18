"""
AJILE12 step 2: inspect the behavioral labels (epochs table) and the electrode groups.
Run from the same folder as ajile12_access.py:
    python inspect_labels.py > labels_output.txt 2>&1
"""
import fsspec
import h5py
import pandas as pd
from dandi.dandiapi import DandiAPIClient
from fsspec.implementations.cached import CachingFileSystem
from pynwb import NWBHDF5IO

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

DANDISET_ID = "000055"
FILEPATH = "sub-01/sub-01_ses-3_behavior+ecephys.nwb"  # same file as before

with DandiAPIClient() as client:
    asset = client.get_dandiset(DANDISET_ID, "draft").get_asset_by_path(FILEPATH)
    s3_url = asset.get_content_url(follow_redirects=1, strip_query=True)

fs = CachingFileSystem(fs=fsspec.filesystem("http"), cache_storage="nwb-cache")
io = NWBHDF5IO(file=h5py.File(fs.open(s3_url, "rb")), load_namespaces=True)
nwb = io.read()

# ---- 1. Behavioral labels -------------------------------------------------
epochs = nwb.intervals["epochs"].to_dataframe()
print("=== epochs table ===")
print("columns:", epochs.columns.tolist())
print(epochs.head(20))
print(f"\n{len(epochs)} rows")

# Find the column that holds the label text and summarise it
label_cols = [c for c in epochs.columns if epochs[c].dtype == object]
print("\ntext columns:", label_cols)
epochs["duration_min"] = (epochs["stop_time"] - epochs["start_time"]) / 60
for c in label_cols:
    try:
        summary = epochs.groupby(epochs[c].astype(str))["duration_min"].agg(["count", "sum"])
        print(f"\n--- total minutes per value of '{c}' ---")
        print(summary.sort_values("sum", ascending=False).head(30))
    except Exception as e:
        print(f"could not summarise {c}: {e}")

# When during the day are the labels? (hours since recording start, which is ~7pm here)
print("\nfirst/last label times (h):",
      round(epochs["start_time"].min() / 3600, 2), round(epochs["stop_time"].max() / 3600, 2))

# ---- 2. Electrode groups --------------------------------------------------
el = nwb.electrodes.to_dataframe()
print("\n=== electrodes per group (total, good) ===")
print(el.groupby("group_name")["good"].agg(total="size", good="sum"))
print("\nlocation values:", el["location"].unique()[:20])

io.close()
