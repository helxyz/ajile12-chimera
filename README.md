# Chimera-like delta synchrony across sleep and wake in human ECoG

Code for the BENG 4825 final project by Helen Zhang and Kevin Guo. The data are AJILE12 (DANDI 000055), streamed directly from DANDI, so no data files are included.

## Setup

    pip install -r requirements.txt      # Python 3.10+

`config.py` holds every frozen setting (band, window, neighbors, lock level, label thresholds, cleaning and exclusion rules, participant roles). Every other script imports from it.

## Files

| File | What it does | Report |
| --- | --- | --- |
| `config.py` | Frozen settings, participant roles, exclusion rules | Sec. 3.6 |
| `pipeline.py` | Band-pass + Hilbert phase, local PLV maps, largest coherent patch vs spatial permutations, window labels, local wPLI | Sec. 3.1–3.2, 3.5 |
| `simulate.py` | Sakaguchi–Kuramoto oscillators on an 8×8 grid, turned into noisy ECoG-like signals | Sec. 3.3 |
| `validate.py` | Positive and negative controls through the pipeline vs ground truth | Sec. 4.1 |
| `make_figure.py` | Simulation figure (true phases vs pipeline vs pipeline with CAR) | Fig. 1 |
| `stress_test.py` | Controls under in-band 1/f noise and volume conduction | Fig. 2 |
| `ajile12_access.py` | Starter: list and stream one AJILE12 file from DANDI | Sec. 2 |
| `inspect_labels.py` | Inspect behavioral labels and electrode groups in one file | Sec. 2 |
| `survey_participants.py` | Survey every participant-day (labels, grid size) to choose participants | Sec. 2, Table 1 |
| `analyze_participant.py` | Per participant: sample blocks, compute maps and labels for every 4-s window | Sec. 2–3 |
| `analyze_results.py` | Per participant: sleep confirmation, spike removal, block-level shares, sleep vs wake tests | Sec. 4.4 |
| `robustness.py` | Time-shift surrogates (H1) and wPLI on a block subsample | Sec. 4.3, 4.5 |
| `robustness_summary.py` | Summarise `robustness.py` across participants | Table 3 |
| `group_analysis.py` | Exclusion rules, per-participant effects, sign test, mixed model | Fig. 5 |
| `sensitivity.py` | Relabel saved windows at lock levels 0.40–0.60, with bootstrap intervals | Fig. 6 |
| `make_example_maps.py` | Example coherence maps and the permutation test for one participant | Fig. 3 |
| `make_talk_figures.py` | H1, coupling and sensitivity summary figures | Figs. 4, 6, 7 |
| `make_raw_example.py` | Raw and delta-filtered traces (presentation only) | talk |

Per-participant outputs go to `results/` (`<subject>_windows.csv`, one row per 4-s window, and `<subject>_maps.npz`, the coherence maps). Figure scripts read from there and need no raw data.

## Run order

    # simulation controls (no data needed)
    python make_figure.py                   # ~15 s
    python stress_test.py                   # ~2 min

    # real data, per participant (~1 h each, mostly download)
    python analyze_participant.py sub-01    # development participant
    python analyze_participant.py sub-04 --skip 3   # ses-3 has only 47 good grid channels
    #   ...repeat for sub-02, 03, 05, 08, 10, 12
    python analyze_results.py sub-01        # repeat for each participant
    python robustness.py sub-01             # repeat for each participant
    python robustness_summary.py

    # group statistics and figures
    python group_analysis.py
    python sensitivity.py
    python make_example_maps.py
    python make_talk_figures.py

## Participant roles and frozen settings

- Thresholds that used no patient data: band, window length, neighbors, no common-average reference, lock level 0.5 (above the 99th percentile of local PLV for independent 1/f signals, 0.40–0.49), label thresholds (from simulation).
- **Development: sub-01.** The settings that needed real data were tuned here: the spike detector, leaving out talking and eating blocks, and the sleep hours. sub-01 is reported separately and never enters a group test.
- **Test: sub-02, 03, 04, 05, 08, 10, 12.** Settings were frozen in `config.py` on 2026-11-24. sub-02, 03 and 05 had been run before the freeze, but no setting was changed because of them, apart from the two rules below. sub-04, 08, 10 and 12 were analyzed only after the freeze.
- sub-06, 07, 09 and 11 have no grid and were excluded on layout before any analysis.

### Disclosed post hoc rules (applied identically to every participant)
- **Sleep confirmation:** a "Sleep/rest" block is kept only if its delta ratio exceeds the 95th percentile of that participant's quiet-wake blocks.
- **Exclusion:** a participant is excluded from group tests if, after cleaning, they have fewer than 10 sleep or quiet-wake blocks, or more than 50% spike-flagged windows. This was written after sub-03 was seen. It excluded sub-03 and sub-12.

### Development notes (sub-01)
- A lock level of 0.7 left nearly every real window "incoherent", so it was replaced by the chance-based 0.5.
- The first spike flag fired in ~95% of windows; it now requires 3 channels at once above 8 robust SDs.

## Key simulation results
- Simulated chimera labelled chimera-like in 47% of 4-s windows, the same rate as labels computed from the true phases; synchrony and incoherence labelled correctly in 100%. The misses fail only the patch test.
- Common-average referencing turns synchrony into "incoherent" and cuts chimera detection to 20%, so it is not used.
- Stress test: negative controls are labelled chimera-like in at most 3 of 45 windows (synchrony, spread 0.5, SNR 0.25) and 0–1 of 45 elsewhere: noise and volume conduction make the pipeline miss chimeras, not invent them.
- Time-shift surrogates need a rhythm whose frequency wanders, as real delta does; the self-test adds a shared frequency wander.
