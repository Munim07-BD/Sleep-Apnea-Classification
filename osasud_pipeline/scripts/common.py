"""Shared paths, constants and helpers for the OSASUD pipeline.

Defaults follow `implementation plan.md` (Phase 1-2). Change them here, not in the step scripts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[1]          # osasud_pipeline/
ROOT = PIPE.parent                                    # repository root
PICKLE = ROOT / "dataset_OSAS.pickle"
NOTEBOOK = ROOT / "preprocess_dataset.ipynb"          # official OSASUD notebook (optional, for cross-check)

DATA = PIPE / "data"                                  # git-ignored: patient-level data
INTERIM = DATA / "interim"
CONTINUOUS = INTERIM / "continuous"                   # step 1: whole night per patient
PPG_DIR = INTERIM / "ppg"                             # step 2: pulses, surrogates, per-second QC
PROCESSED = DATA / "processed"
EVENTS_DIR = PROCESSED / "events"                     # step 3: one file per event, by category
WINDOWS_DIR = PROCESSED / "windows_60s"               # step 4: notebook-style 60 s windows
REPORTS = PIPE / "reports"

SEED = 42

# pickle column -> (key, samples per second, role). Roles follow project goal 4.2 and the plan's leakage rule.
CHANNELS = {
    "signal_pleth": ("pleth", 80, "wearable"),
    "SpO2(%)": ("spo2", 1, "wearable"),
    "PI(%)": ("pi", 1, "wearable"),
    "HR(bpm)": ("hr", 1, "excluded_leakage_rule"),
    "PSG_Thorax": ("thorax", 10, "effort_reference"),
    "PSG_Abdomen": ("abdomen", 10, "effort_reference"),
    "PSG_Flow": ("flow", 20, "excluded"),
    "PSG_Snore": ("snore", 10, "excluded"),
    "PSG_Position": ("position", 10, "excluded"),
    "RR(rpm)": ("rr", 1, "excluded"),
    "PVCs(/min)": ("pvcs", 1, "excluded"),
    "signal_ecg_i": ("ecg_i", 80, "excluded"),
    "signal_ecg_ii": ("ecg_ii", 80, "excluded"),
    "signal_ecg_iii": ("ecg_iii", 80, "excluded"),
}
ROLE_TEXT = {
    "wearable": "wearable model input",
    "excluded_leakage_rule": "excluded: monitor HR source not confirmed optical (plan leakage rule); "
                             "use PPG-derived pulse rate instead",
    "effort_reference": "effort reference only (E4 / teacher model)",
    "excluded": "excluded from wearable model",
}
FS = {key: fs for key, fs, _ in CHANNELS.values()}

EVENT_CODES = {"NONE": 0, "HYPOPNEA": 1, "APNEA-OBSTRUCTIVE": 2, "APNEA-CENTRAL": 3, "APNEA-MIXED": 4}
CODE_TO_TYPE = {1: "HYP", 2: "OA", 3: "CA", 4: "MA"}
TYPE_FOLDER = {"OA": "apnea/obstructive", "CA": "apnea/central", "MA": "apnea/mixed",
               "HYP": "hypopnea", "NORMAL": "normal_breathing"}
APNEA_TYPES = ("OA", "CA", "MA")

# Windows (plan, Phase 2)
BASELINE_S = 30
RECOVERY_S = 45
RECOVERY_TEST_S = (30, 60)          # also stored so 30/60 s can be tested
STORE_POST_S = max(RECOVERY_S, *RECOVERY_TEST_S)

# Quality control (plan, Phase 2)
QC_MAX_PPG_MISSING = 0.10
QC_MAX_PPG_FLAT_CLIPPED = 0.10
QC_SPO2_VALID = (50.0, 100.0)
QC_MAX_SPO2_MISSING = 0.10          # assumption: plan gives no SpO2 rejection threshold; same as PPG
QC_PULSE_INTERVAL_S = (0.33, 2.0)
QC_MAX_IMPLAUSIBLE_BEATS = 0.20
MASSIE_IRREGULAR_REL = 0.20         # Massie et al. 2023: |dPP| > 20 % of neighbouring mean
MASSIE_MAX_IRREGULAR = 0.20

# PPG processing (plan, Phase 2; Massie et al. 2023 for PPGDR)
PULSE_BAND = (0.5, 8.0)
BASELINE_LOWPASS = 0.7
RESP_BAND = (0.1, 0.5)
SURR_FS = 4
PPGDR_HIGHPASS = 0.15
PPGDR_MA_S = 6
PPGDR_IQR_S = 30
MIN_RUN_S = 20                      # shortest gap-free PPG stretch that is processed
PPG_RAILS = (0.0, 195.0)            # OSASUD pleth is stored as integers 0-195; samples on a rail = clipped
WEARABLE_FS = 25                    # E5: 80 -> 25 Hz with resample_poly(x, 5, 16)


def runs(codes: np.ndarray):
    """Yield (start, end_exclusive, value) for contiguous runs of equal values."""
    codes = np.asarray(codes)
    if len(codes) == 0:
        return
    change = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    for s, e in zip(np.r_[0, change], np.r_[change, len(codes)]):
        yield int(s), int(e), codes[s]


def true_segments(mask: np.ndarray, min_len: int = 1):
    """(start, end_exclusive) of runs of True with length >= min_len."""
    return [(s, e) for s, e, v in runs(np.asarray(mask, bool)) if v and e - s >= min_len]


def patient_files(folder: Path):
    return sorted(folder.glob("p*.npz"))
