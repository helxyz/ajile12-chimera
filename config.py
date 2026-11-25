"""
FROZEN SETTINGS — fixed on 2026-11-24, before sub-04 and sub-08 were analyzed.

Every analysis script imports from here. Do not change a value after this date without
recording it under "Deviations" in README.md (what changed, when, and why).

Where each value came from
  - simulation / chance calculations (no patient data): BAND, WIN_S, K_NEIGHBORS, NO_CAR,
    LOCK_LEVEL (99th percentile of local PLV for independent 1/f signals = 0.49)
  - development participant sub-01 only: SPIKE_* (v1 flagged 95% of windows), separating
    talking/eating from quiet wake (artifacts), SLEEP_HOURS
  - chosen after looking at sub-02 / sub-03 / sub-05 (disclosed as post-hoc): EXCLUSION rules
"""

# --- signal ---------------------------------------------------------------
FS = 500.0
BAND = (1.0, 4.0)          # delta
WIN_S = 4.0                # coherence window (s)
EDGE_S = 4.0               # trimmed from each block end (filter edge effects)
USE_CAR = False            # common-average reference erases global synchrony (simulation)

# --- coherence map and labels ----------------------------------------------
K_NEIGHBORS = 4            # 4 nearest electrodes, made symmetric
SYNC_LEVEL = 0.85          # synchrony: mean coherence >= this ...
MIN_SPREAD = 0.12          # ... and spread below this
LOCK_LEVEL = 0.5           # "locked": above chance for independent 1/f signals (99th pct 0.49)
FRAC_RANGE = (0.1, 0.9)    # chimera-like: 10-90% of electrodes in the coherent group
CLUSTER_Q = 95             # coherent patch larger than 95th pct of spatial permutations
N_PERM = 200

# --- states ------------------------------------------------------------------
SLEEP_HOURS = (3, 12)      # hours after the 7 pm recording start (~10 pm - 7 am)
QUIET_WAKE = {"TV", "Computer/phone"}
TALK_WAKE = {"Talk", "Talk, TV", "Eat, Talk", "Eat, TV"}
SLEEP_CONFIRM_Q = 0.95     # sleep block kept if delta ratio > this quantile of quiet-wake blocks

# --- interictal spikes -------------------------------------------------------
SPIKE_K = 8.0              # robust SDs, 10-60 Hz
SPIKE_MIN_CHANNELS = 3

# --- participants --------------------------------------------------------------
DEVELOPMENT = ["sub-01"]                       # settings tuned here; reported separately
SEEN_TEST = ["sub-02", "sub-03", "sub-05"]     # analyzed before freezing (settings unchanged since)
HELD_OUT = ["sub-04", "sub-08", "sub-10", "sub-12"]                # analyzed only after freezing
MIN_BLOCKS_PER_STATE = 10                      # EXCLUSION: < 10 confirmed-sleep or quiet-wake blocks
MAX_SPIKE_FRACTION = 0.5                       # EXCLUSION: > 50% of windows spike-flagged
MIN_WINDOWS_PER_BLOCK = 5

# --- sensitivity analysis -----------------------------------------------------
LOCK_LEVELS_SENSITIVITY = [0.40, 0.45, 0.50, 0.55, 0.60]

# --- robustness checks (fixed from simulation, no patient data) ---------------
WPLI_LOCK_LEVEL = 0.6      # 99th percentile of local wPLI for independent 1/f signals (0.597)
N_TIME_SHIFT = 20          # time-shift surrogates per block for the cluster null
