# Chimera-like synchrony pipeline (AJILE12 project)

| File | What it does |
| --- | --- |
| `pipeline.py` | Phases (filter + Hilbert), local phase-locking maps, largest coherent cluster, window labels |
| `simulate.py` | Sakaguchi–Kuramoto oscillators at electrode coordinates, turned into noisy ECoG-like signals |
| `validate.py` | Positive control: simulated chimera / synchrony / incoherence through the pipeline, vs ground truth |
| `make_figure.py` | Makes `positive_control.png` (frozen settings; label rates over all 15 windows) |
| `config.py` | **Frozen settings and exclusion rules (fixed 2026-11-24).** Every script imports from here |
| `stress_test.py` | Simulated chimera / synchrony / incoherence under in-band 1/f noise and volume conduction |
| `robustness.py` | Real data: time-shift cluster null (H1) and wPLI check on a subsample of blocks |
| `robustness_summary.py` | Summarises `robustness.py` across participants |
| `sensitivity.py` | Relabels saved windows at lock levels 0.40–0.60 and repeats the sleep vs wake comparison |
| `group_analysis.py` | Exclusion rules, per-participant effects, sign test and mixed model across participants |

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


## Train / test split and frozen settings (added Nov 24)
Settings tuned on a participant cannot be tested on that participant, so participants have roles
(`config.py`):
- **Development: sub-01.** Settings that needed real data were tuned here (spike detector, separating
  talking/eating, sleep hours). Reported separately, never in a group test.
- **Seen test: sub-02, sub-03, sub-05.** Analyzed before the freeze; no setting was changed because of them,
  except the exclusion rules (see Deviations).
- **Held out: sub-04, sub-08.** Analyzed only after the freeze. The cleanest test.
Settings from simulation or chance levels (band, window, neighbors, no CAR, lock level 0.5) used no
patient data at all.

### Exclusion rules (applied identically to everyone)
A participant is excluded from the group test if, after sleep confirmation and spike removal, they have
fewer than 10 confirmed-sleep or quiet-wake blocks, or more than 50% of windows are spike-flagged.

### Deviations (post-hoc decisions, disclosed)
- 2026-11-24: exclusion rules written after seeing sub-03 (6 sleep blocks, 67% spike windows).
  Applied to every participant, including those analyzed later.

## Simulation findings (Nov 24)
- Positive control, frozen settings: the simulated chimera is labeled chimera-like in 47% of 4-s windows,
  both from the true phases and from the noisy pipeline; synchrony and incoherence are labeled correctly in
  100%. The label is conservative (misses about half of true-chimera windows) but the pipeline loses nothing
  relative to ground truth.
- Stress test (1/f noise inside the delta band, volume conduction): chimera detection holds down to
  amplitude SNR 1, drops at 0.5, disappears at 0.25. Strong volume conduction (spread 1 electrode spacing)
  smears a chimera into "synchrony". False chimera labels on negative controls stay at or below 3% in every
  condition: noise and volume conduction make the pipeline miss chimeras, not invent them.
- wPLI discounts zero-lag coupling, so it also misses near-zero-lag synchrony (the simulated chimera's
  locked region is nearly zero-lag): used as a continuous check, not as a replacement label.
  Chance level for local wPLI (independent 1/f signals): mean 0.33, 99th percentile 0.60 -> lock 0.6.
- Time-shift surrogates only work if the rhythm is not perfectly periodic: a time-shifted perfect 2-Hz
  sine is still locked (constant offset). Real delta activity wanders in frequency (real surrogates drop
  to chance, ~0.27), and the self-test adds a shared frequency wander to mimic this.
- Re-computed PLV chance for independent 1/f signals with 4 nearest neighbors: 99th percentile 0.40
  (earlier estimate with edge-only neighbors: 0.49). The frozen lock level 0.5 is above both.

## Run order (on the Mac, in ~/ajile12)
    python make_figure.py                         # 15 s
    python stress_test.py                         # ~2 min
    caffeinate -i python analyze_participant.py sub-04 --skip 3 > sub04_log.txt 2>&1
    caffeinate -i python analyze_participant.py sub-08 > sub08_log.txt 2>&1
    python analyze_results.py sub-04; python analyze_results.py sub-08     # (and any not yet done)
    caffeinate -i python robustness.py sub-02 > rob02_log.txt 2>&1        # repeat for 01, 03, 04, 05, 08
    python robustness_summary.py
    python sensitivity.py
    python group_analysis.py

## Prediction for held-out participants (written 2026-11-24, before running sub-04 / sub-08)
Chimera-like share of windows (lock 0.5) lower in confirmed sleep than in quiet wake.
"Incoherent" share: no prediction (direction varied across seen participants).
- 2026-11-24: added sub-10 and sub-12 (the remaining participants with grids) as held-out participants,
  after seeing sub-04/sub-08 results. Settings and prediction unchanged.
