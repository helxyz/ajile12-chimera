"""
AJILE12 starter: stream one participant-day from DANDI (dandiset 000055)
without downloading the whole file, then make the two proposal plots:
  1. a few raw ECoG channels
  2. the electrode layout

Setup (once):
    pip install dandi pynwb fsspec aiohttp requests h5py matplotlib numpy pandas

Run section by section (e.g. in Jupyter / VS Code cells).
"""

# %% 1. List the files in the dandiset
from dandi.dandiapi import DandiAPIClient

DANDISET_ID = "000055"

with DandiAPIClient() as client:
    dandiset = client.get_dandiset(DANDISET_ID, "draft")
    assets = list(dandiset.get_assets())

paths = sorted(a.path for a in assets)
print(f"{len(paths)} files")
for p in paths[:20]:
    print(p)  # expect one .nwb per participant-day, e.g. sub-XX/sub-XX_ses-N_....nwb

# %% 2. Pick one file and get its streaming URL
FILEPATH = paths[0]  # change to any participant/day you want

with DandiAPIClient() as client:
    asset = client.get_dandiset(DANDISET_ID, "draft").get_asset_by_path(FILEPATH)
    s3_url = asset.get_content_url(follow_redirects=1, strip_query=True)
print(s3_url)

# %% 3. Open it remotely (with a local cache, so repeated reads are fast)
import fsspec
import h5py
from fsspec.implementations.cached import CachingFileSystem
from pynwb import NWBHDF5IO

fs = CachingFileSystem(fs=fsspec.filesystem("http"), cache_storage="nwb-cache")
f = fs.open(s3_url, "rb")
h5 = h5py.File(f)
io = NWBHDF5IO(file=h5, load_namespaces=True)
nwb = io.read()

print(nwb)  # overview of what's inside

# %% 4. Find what you need: ECoG, electrodes, behavioral labels
print("Acquisition:", list(nwb.acquisition))
print("Processing:", {k: list(v.data_interfaces) for k, v in nwb.processing.items()})
print("Intervals:", list(nwb.intervals) if nwb.intervals else None)

# The coarse behavioral labels (sleep / wake / etc.) should be in one of the
# intervals tables or processing modules printed above. Inspect it like this:
# labels = nwb.intervals["<name>"].to_dataframe(); print(labels.head())

# %% 5. Electrodes: positions and grouping (needed for neighbors on the grid)
electrodes = nwb.electrodes.to_dataframe()
print(electrodes.head())
print(electrodes.columns.tolist())  # look for x, y, z, group, good/bad flags

# %% 6. ECoG: read only a small slice (streaming reads only what you ask for)
import numpy as np

ecog = nwb.acquisition["ElectricalSeries"]
fs_hz = ecog.rate if ecog.rate is not None else 1 / np.median(np.diff(ecog.timestamps[:1000]))
print("shape (time, channels):", ecog.data.shape, "| sampling rate:", fs_hz)

start_s, dur_s = 3600, 10  # 10 s starting 1 h into the day
i0, i1 = int(start_s * fs_hz), int((start_s + dur_s) * fs_hz)
chunk = ecog.data[i0:i1, :]  # only this slice is downloaded
t = np.arange(chunk.shape[0]) / fs_hz + start_s

# %% 7. Plot 1: a few raw channels
import matplotlib.pyplot as plt

chans = list(range(0, min(chunk.shape[1], 64), 8))  # every 8th channel
fig, ax = plt.subplots(figsize=(10, 5))
spread = 4 * np.nanstd(chunk[:, chans])
for k, c in enumerate(chans):
    ax.plot(t, chunk[:, c] + k * spread, lw=0.6)
ax.set_yticks([k * spread for k in range(len(chans))])
ax.set_yticklabels([f"ch {c}" for c in chans])
ax.set_xlabel("time (s)")
ax.set_title(f"{FILEPATH}: raw ECoG")
plt.tight_layout()
plt.savefig("plot1_raw_ecog.png", dpi=150)

# %% 8. Plot 2: electrode layout (x/y from the electrodes table)
if {"x", "y"}.issubset(electrodes.columns):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(electrodes["x"], electrodes["y"], s=20)
    for i, (x, y) in enumerate(zip(electrodes["x"], electrodes["y"])):
        ax.annotate(str(i), (x, y), fontsize=6)
    ax.set_aspect("equal")
    ax.set_title("Electrode positions")
    plt.tight_layout()
    plt.savefig("plot2_electrodes.png", dpi=150)

# %% Done: close the file when finished
io.close()
