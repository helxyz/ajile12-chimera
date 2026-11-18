# Chimera-like synchrony pipeline (AJILE12 project)

| File | What it does |
| --- | --- |
| `pipeline.py` | Phases (filter + Hilbert), local phase-locking maps, largest coherent cluster, window labels |
| `simulate.py` | Sakaguchi–Kuramoto oscillators at electrode coordinates, turned into noisy ECoG-like signals |
| `validate.py` | Positive control: simulated chimera / synchrony / incoherence through the pipeline, vs ground truth |
| `make_figure.py` | Makes `positive_control.png` |

Run on your Mac (needs numpy, scipy, matplotlib):

    python validate.py        # ~5-10 min
    python make_figure.py

## Settings validated so far (8×8 grid, delta band 1–4 Hz, 4-s windows, 4 edge neighbors)
- No common-average reference: CAR erases global synchrony and most of a chimera (see figure).
- Window labels: synchrony (mean coherence ≥ 0.85, low spread), incoherent (no electrodes locked ≥ 0.5),
  chimera-like (locked patch ≥ 0.5 that is spatially clustered vs shuffled positions), mixed (scattered).
- "Locked" = 0.5: above the 99th percentile (0.49) of local PLV for independent 1/f signals,
  1–4 Hz, 4-s windows, 4 neighbors (chance mean 0.29).
- Neighbors: 4 nearest electrodes (symmetric), so curved grids and missing channels leave no one isolated.
- Agreement with ground truth: 73–100% at signal-to-noise 1–2.

## Real data
`analyze_participant.py <subject>` samples labelled 2-min blocks (night "Sleep/rest", quiet wake = TV /
Computer, talking/eating wake kept separate because of movement artifacts),
reads only the good GRID channels, and writes `results/<subject>_windows.csv` (one row per 4-s window)
and `results/<subject>_maps.npz` (coherence maps). Neighbor factor 1.35 keeps every electrode on a
curved grid connected; tested on a simulated curved grid with 4 bad channels (labels match ground truth).

Participants with a 64-contact grid: sub-01 (development), sub-02, sub-03, sub-05 (core),
sub-04 (skip ses-3: 47 good channels), sub-08 (extra). sub-12 has little wake; sub-10 has a 53-contact grid;
sub-06, 07, 09, 11 have no grid.

## Lessons from the sub-01 test run (Nov 17)
- Simulation-calibrated lock level 0.7 was too strict for real ECoG: almost every sleep window came out
  "incoherent". Real local PLV: sleep 0.46, quiet wake 0.42, talking 0.67 (chance 0.29). Now 0.5.
- Spike flag v1 fired in ~95% of windows; now needs 3 channels at once above 8 robust SDs.
- Talking/eating blocks: twice the amplitude and much higher coherence than other blocks -> likely artifacts.
- Block-average coherence maps were nearly identical across sleep and quiet-wake blocks (r = 0.84–0.92):
  much of the spatial pattern is fixed (anatomy / electrode contact), not moment-to-moment dynamics.
  Planned control: z-score each electrode against its own day-long mean and test clustering on the residuals.
