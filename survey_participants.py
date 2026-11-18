"""
AJILE12 step 3: survey every participant-day (labels + grid), to choose participants.
Reads only the small tables (epochs, electrodes), not the ECoG, so it is fairly quick.
Run:  python survey_participants.py > survey_output.txt 2>&1
Also writes survey.csv.
"""
import fsspec
import h5py
import pandas as pd
from dandi.dandiapi import DandiAPIClient
from fsspec.implementations.cached import CachingFileSystem
from pynwb import NWBHDF5IO

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 100)

DANDISET_ID = "000055"
WAKE_ACTIVE = {"Talk", "TV", "Talk, TV", "Computer/phone", "Eat, Talk", "Eat, TV"}

with DandiAPIClient() as client:
    ds = client.get_dandiset(DANDISET_ID, "draft")
    assets = sorted(ds.get_assets(), key=lambda a: a.path)
    urls = {a.path: a.get_content_url(follow_redirects=1, strip_query=True) for a in assets}

fs = CachingFileSystem(fs=fsspec.filesystem("http"), cache_storage="nwb-cache")
rows = []
for path, url in urls.items():
    try:
        with fs.open(url, "rb") as f, h5py.File(f) as h5, NWBHDF5IO(file=h5, load_namespaces=True) as io:
            nwb = io.read()
            ep = nwb.intervals["epochs"].to_dataframe()
            ep["min"] = (ep["stop_time"] - ep["start_time"]) / 60
            ep["start_h"] = ep["start_time"] / 3600  # hours since 7 pm start

            sleep = ep[ep["labels"] == "Sleep/rest"]
            night_sleep = sleep[(sleep["start_h"] >= 3) & (sleep["start_h"] < 12)]  # ~10 pm to 7 am
            wake = ep[ep["labels"].isin(WAKE_ACTIVE)]

            el = nwb.electrodes.to_dataframe()
            grid = el[el["group_name"] == "GRID"]
            rows.append(dict(
                file=path,
                subject=path.split("/")[0],
                sleep_min=round(sleep["min"].sum()),
                night_sleep_min=round(night_sleep["min"].sum()),
                active_wake_min=round(wake["min"].sum()),
                grid_total=len(grid),
                grid_good=int(grid["good"].sum()) if len(grid) else 0,
                groups=",".join(sorted(el["group_name"].unique())),
            ))
            print("ok  ", path)
    except Exception as e:
        print("FAIL", path, e)
        rows.append(dict(file=path, subject=path.split("/")[0], error=str(e)))

df = pd.DataFrame(rows)
df.to_csv("survey.csv", index=False)
print("\n=== per file ===")
print(df.drop(columns=["groups"], errors="ignore"))
print("\n=== per subject ===")
num = ["night_sleep_min", "active_wake_min", "grid_total", "grid_good"]
print(df.groupby("subject")[num].agg({"night_sleep_min": "sum", "active_wake_min": "sum",
                                       "grid_total": "max", "grid_good": "min"}))
