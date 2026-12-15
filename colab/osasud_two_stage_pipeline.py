# %% [markdown]
# # OSASUD two-stage pipeline: detect, then classify suspected respiratory events
#
# Project: *classification of suspected respiratory events into obstructive (OA), central (CA), mixed (MA)
# or indeterminate*, using only signals a smart ring or watch could provide.
#
# This notebook follows the sequence proposed in **samsung.pdf** ("A much stronger wearable approach"):
#
# ```
#  wearable signals            Stage 1                     Stage 2                              night
#  PPG  -> pulse rate, HRV,    detect a probable           classify the event:                  aggregate
#          pulse amplitude,    apnea/hypopnea event        respiratory modulation persists      events
#          pulse timing, PDR   using respiratory           -> P(obstructive) up                 across the
#  red/IR -> SpO2, desat       modulation + SpO2 +         modulation disappears                night
#          depth, duration,    cardiovascular response     -> P(central) up
#          ODI                                             no effort, then effort -> mixed
#  (IMU: not in OSASUD)       [variant C: apnea gate]       output P(OA), P(CA), P(MA), P(not an apnea)
#                                                          or INDETERMINATE
# ```
#
# | Section | samsung.pdf step |
# |---|---|
# | 3 | Wearable signals: "From PPG" and "From red/IR PPG" |
# | 5-6 | **Stage 1**: detect a probable apnea/hypopnea event |
# | 7-8 | **Stage 2**: classify the event, probabilities instead of a hard answer, indeterminate |
# | 8.4 | Model comparison from the OSASUD Classification Plan: Random Forest vs gradient boosting, phase thirds |
# | 8.5 | Signal baselines E1 (SpO2 only) and E2 (PPG only) against E3 (both) |
# | 8.6 | E7: obstructive vs central only, mixed apneas left out |
# | 8.7 | Deep models M3-M6 from the OSASUD Classification Plan; main comparison M5 vs M6 (phase-aware) |
# | 8.8 | M7 from the OSASUD Classification Plan: calibrated ensemble of M2 (gradient boosting) and M6 |
# | 8.9 | Optuna tuning from the OSASUD Classification Plan: M2, M5, M6 and the control, one study per fold |
# | 9 | Aggregate events across the night |
# | 10 | E5: the whole pipeline again with the PPG resampled to 25 Hz (a watch's rate) |
# | 11 | E4: the effort belts added as an upper bound (not a wearable signal) |
# | 12 | Remaining items of the OSASUD Classification Plan: pulse-rate variability and pulse shape, patient balancing, coverage per class, variation across patients |
# | 13 | Three further samsung.pdf checks: whole-night ODI as an input, the UCD database (SpO2 only), PPG-derived respiration on simulated apnoea |
# | 14 | Lab channels (airflow, belts, snoring, position, SpO2): how high typing accuracy can go when the model sees what the scorers saw (not a wearable model) |
#
# Stage 2 is run in three variants:
#
# * **A (as in samsung.pdf):** every Stage 1 detection is a *suspected apnea* and gets P(OA), P(CA), P(MA),
#   or INDETERMINATE. The typing model is trained on Stage 1's own detections of training patients, so it
#   sees the same event boundaries it will meet on new patients.
# * **B (extension):** samsung.pdf's training examples also include **normal breathing**. Variant B is trained
#   on Stage 1's own detections and can also answer **"not an apnea"** for hypopneas and false alarms.
# * **C (gate that keeps central apneas):** a separate apnea / not-an-apnea **gate** between Stage 1 and
#   Stage 2. Its threshold is set on training patients to be as strict as possible while still passing
#   >= 90 % of central apneas (and >= 75 % of obstructive and mixed ones). Detections it passes are typed
#   by variant A's model; the rest are reported as "not an apnea".
#
# **Inputs: PPG waveform and SpO2 only.** ECG, monitor heart rate and respiratory rate, airflow, snoring,
# position and the effort belts are never model inputs (project goal, section 4.2). The belts and airflow
# are only behind the expert labels. The one exception is experiment E4 (section 11), which adds the belts
# to the typing model as an upper bound; it never feeds the pipeline. Section 14 goes one step further and types the
# apneas from the lab channels alone (airflow, belts, snoring, position, SpO2); it is not a wearable model either.
#
# **Labels.** Stage 1 uses `anomaly` (any apnea or hypopnea: a yes/no target is exactly what detection
# needs). Stage 2 uses `event`, which keeps the subtype; `anomaly` would lose it.
#
# Everything is evaluated on **held-out patients** (5 patient-wise folds); every threshold is chosen on
# training patients only. Runtime in Colab (CPU): about 40 min, mostly loading the 3.3 GB pickle and finding
# pulse beats in 30 nights.

# %% [markdown]
# ## 1. Setup
# In Colab this clones the project repository (only the data parts and helper scripts) and rebuilds
# `dataset_OSAS.pickle` from its gzip parts, checking the SHA-256. Locally it uses the existing pickle.

# %%
import gc
import subprocess
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/Munim07-BD/Sleep-Apnea-Classification.git"


def find_root() -> Path:
    if IN_COLAB:
        root = Path("/content/Sleep-Apnea-Classification")
        if not root.exists():
            subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO_URL, str(root)],
                           check=True)
            subprocess.run(["git", "-C", str(root), "sparse-checkout", "set", "dataset_OSAS_parts", "scripts"],
                           check=True)
        return root
    for d in [Path.cwd(), *Path.cwd().parents]:
        if (d / "dataset_OSAS.pickle").exists() or (d / "dataset_OSAS_parts").exists():
            return d
    raise FileNotFoundError("Run this notebook inside the project folder, or in Colab.")


ROOT = find_root()
PICKLE = ROOT / "dataset_OSAS.pickle"
if not PICKLE.exists():
    subprocess.run([sys.executable, str(ROOT / "dataset_OSAS_parts" / "restore.py")], check=True)
OUT = ROOT / "outputs" / "two_stage"       # git-ignored: patient-level tables
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts"))
print("Project root:", ROOT)

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt
from scipy.stats import pearsonr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(x, **_):
        return x
try:
    display
except NameError:
    display = print

SEED = 42
FS, SURR_FS = 80, 4               # PPG rate; respiratory surrogates resampled to 4 Hz
BELT_FS = 10                      # thoracic and abdominal effort belts (only for E4, section 11)
FLOW_FS = 20                      # nasal airflow; snoring and position are at 10 Hz (only for section 14)
MIN_RUN_S = 20                    # shortest gap-free PPG stretch used for beat detection
PPG_RAILS = (0.0, 195.0)          # OSASUD pleth is stored as integers 0-195; values on a rail are clipped
QC_PULSE_INTERVAL_S = (0.33, 2.0)
QC_SPO2_VALID = (50.0, 100.0)     # outside = missing (same rule as the dataset authors)
# Quality rule for an event window (implementation plan, phase 2)
BASELINE_S, RECOVERY_S = 30, 45
QC_MAX_PPG_MISSING, QC_MAX_PPG_FLAT_CLIPPED = 0.10, 0.10
QC_MAX_IMPLAUSIBLE_BEATS, QC_MAX_SPO2_MISSING = 0.20, 0.10
CLASSES = ["OA", "CA", "MA"]
NOT_APNEA = "NOT_APNEA"
S2_CLASSES = CLASSES + [NOT_APNEA]
LABEL = {"APNEA-OBSTRUCTIVE": "OA", "APNEA-CENTRAL": "CA", "APNEA-MIXED": "MA", "HYPOPNEA": "HYP"}
MIN_EVENTS, MIN_PATIENTS = 100, 8  # go / no-go per class

# Stage 1
LOOKBACK_S, LOOKAHEAD_S = 60, 45  # SpO2 and pulse responses come after the breathing change
TRAIN_STRIDE = 3                  # train on every 3rd second (neighbours are near-duplicates)
SMOOTH_S, MERGE_GAP_S, MIN_EVENT_S = 5, 3, 10
DET_TAU_GRID = np.round(np.arange(0.05, 0.81, 0.025), 3)
# Stage 2 indeterminate rule
TAU_GRID = np.round(np.arange(0.26, 0.96, 0.01), 2)
MIN_COVERAGE, MIN_CLASS_COVERAGE = 0.70, 0.50
# Variant C gate: as strict as possible while passing at least these shares of each apnea type
GATE_MIN_KEEP = {"CA": 0.90, "OA": 0.75, "MA": 0.75}
GATE_GRID = np.round(np.arange(0.0, 0.96, 0.01), 2)

SOS_PULSE = butter(3, (0.5, 8.0), btype="bandpass", fs=FS, output="sos")
SOS_BASE = butter(2, 0.7, btype="lowpass", fs=FS, output="sos")
SOS_RESP = butter(2, (0.1, 0.5), btype="bandpass", fs=SURR_FS, output="sos")

# %% [markdown]
# ## 2. Load the dataset (authors' notebook, cells 2 and 4)
# Same load as the authors' `preprocess_dataset.ipynb`, but through a whitelisted unpickler
# (`scripts/safe_pickle.py`): a plain `pickle.load` can run code hidden in a pickle file. The cross-table
# shows why Stage 2 needs `event`: every `anomaly=True` second hides four different event types.

# %%
import safe_pickle


def flatten_wave(col: pd.Series, n: int) -> np.ndarray:
    """Concatenate per-second arrays; a missing second becomes n NaNs."""
    out = np.full(len(col) * n, np.nan, np.float32)
    for i, v in enumerate(col.to_numpy()):
        v = np.asarray(v, np.float32).reshape(-1)
        if v.size == n:
            out[i * n:(i + 1) * n] = v
    return out


dataset = safe_pickle.load(PICKLE)
print(dataset.shape, "rows x columns;", dataset["patient"].nunique(), "patients")
display(pd.crosstab(dataset["event"], dataset["anomaly"], margins=True))
series = {}
for pat in tqdm(sorted(dataset["patient"].unique(), key=int), desc="patients"):
    temp = dataset[dataset["patient"] == pat].sort_values("timestamp_datetime")
    series[f"p{int(pat):02d}"] = {
        "event": temp["event"].to_numpy(str),
        "anomaly": temp["anomaly"].to_numpy(bool),
        "spo2": temp["SpO2(%)"].to_numpy(float),
        "pleth": flatten_wave(temp["signal_pleth"], FS),
        "thorax": flatten_wave(temp["PSG_Thorax"], BELT_FS),      # effort belts: only for E4 (section 11)
        "abdomen": flatten_wave(temp["PSG_Abdomen"], BELT_FS),
        "flow": flatten_wave(temp["PSG_Flow"], FLOW_FS),          # lab channels: only for section 14
        "snore": flatten_wave(temp["PSG_Snore"], BELT_FS),
        "position": flatten_wave(temp["PSG_Position"], BELT_FS),
    }
del dataset, temp
gc.collect()

# %% [markdown]
# ## 3. Wearable signals (samsung.pdf: "From PPG", "From red/IR PPG")
# For every gap-free PPG stretch: pulse peaks (0.5-8 Hz band-pass, >= 0.33 s apart, prominence relative to
# the local 5 s spread) and per beat the **amplitude**, **interval** (pulse timing, HRV) and **baseline**.
# These three, interpolated to 4 Hz and band-passed 0.1-0.5 Hz, are the **PPG-derived respiration (PDR)**;
# their 10 s rolling spread is the respiratory modulation strength. **Pulse rate** and **pulse amplitude**
# are kept at 1 Hz. SpO2 outside 50-100 % is set to missing. The 80 Hz PPG waveform is then dropped to save
# memory; a 25 Hz copy (0.05-8 Hz band-pass, unclean seconds missing) is kept for the deep models (section 8.7).
# A second, raw 25 Hz copy is kept for experiment E5 (section 10). The effort belts are kept apart from the
# wearable signals (`effort_raw`) and used only in experiment E4 (section 11).
#
# Per beat, the pulse shape is kept too (rise time from foot to peak, width at half amplitude); it is used only
# in section 12. Not available in OSASUD: the IMU (samsung.pdf: body position, movement, arousals).

# %%
def runs(a: np.ndarray):
    change = np.flatnonzero(a[1:] != a[:-1]) + 1
    starts, ends = np.r_[0, change], np.r_[change, len(a)]
    return zip(starts, ends, a[starts])


def seg_runs(mask: np.ndarray, min_len: int = 1):
    return [(int(s), int(e)) for s, e, v in runs(np.asarray(mask, bool)) if v and e - s >= min_len]


def ppg_filters(fs, band=(0.5, 8.0)):
    return (butter(3, band, btype="bandpass", fs=fs, output="sos"),
            butter(2, 0.7, btype="lowpass", fs=fs, output="sos"))


def process_night(s: dict, fs: int = FS, band=None, min_ibi=None) -> dict:
    """Beats, PPG-derived respiration, pulse rate / amplitude and quality per second; fs = PPG rate (E5: 25 Hz).
    band and min_ibi (pulse band-pass and shortest beat interval) are changed only for the neck PPG of section 13."""
    n = len(s["event"])
    sos_pulse, sos_base = (SOS_PULSE, SOS_BASE) if fs == FS and band is None else ppg_filters(fs, band or (0.5, 8.0))
    xs = s["pleth"].reshape(-1, fs)
    missing = np.isnan(xs).mean(axis=1) > 0.5
    span = (np.max(np.where(np.isnan(xs), -np.inf, xs), axis=1)
            - np.min(np.where(np.isnan(xs), np.inf, xs), axis=1))
    flat_clip = ~missing & ((span <= 2) | (np.isin(xs, PPG_RAILS).mean(axis=1) >= 0.25))
    good_s = ~np.isnan(xs).any(axis=1) & ~flat_clip
    ok_runs = seg_runs(good_s, MIN_RUN_S)

    T, A, B, I, R, W = [], [], [], [], [], []
    for a, e in ok_runs:
        x = s["pleth"][a * fs:e * fs].astype(float)
        bp, base = sosfiltfilt(sos_pulse, x), sosfiltfilt(sos_base, x)
        lstd = pd.Series(bp).rolling(5 * fs, center=True, min_periods=fs).std().bfill().ffill().to_numpy()
        pk, _ = find_peaks(bp, distance=int((min_ibi or QC_PULSE_INTERVAL_S[0]) * fs), prominence=0.6 * lstd)
        if len(pk) < 3:
            continue
        trough = np.minimum.reduceat(bp, np.r_[0, pk])[:len(pk)]
        t = a + pk / fs
        T.append(t), A.append(bp[pk] - trough), B.append(base[pk]), I.append(np.r_[np.nan, np.diff(t)])
        # pulse shape (section 12): rise time from the foot to the peak, width at half the beat's amplitude
        foot = np.array([s0 + int(np.argmin(bp[s0:p1])) for s0, p1 in zip(np.r_[0, pk[:-1]], pk)])
        nxt = np.r_[foot[1:], min(len(bp), pk[-1] + int(QC_PULSE_INTERVAL_S[1] * fs))]
        half = trough + (bp[pk] - trough) / 2
        R.append((pk - foot) / fs)
        W.append(np.array([(bp[f0:f1] > h).sum() for f0, f1, h in zip(foot, nxt, half)]) / fs)
    beats = {k: (np.concatenate(v) if v else np.array([]))
             for k, v in zip(("t", "amp", "base", "ibi", "rise", "width"), (T, A, B, I, R, W))}
    plaus = (beats["ibi"] >= QC_PULSE_INTERVAL_S[0]) & (beats["ibi"] <= QC_PULSE_INTERVAL_S[1])

    sec_t = np.arange(n) + 0.5
    grid = np.arange(n * SURR_FS) / SURR_FS
    pr, pa = np.full(n, np.nan), np.full(n, np.nan)
    surr = {k: np.full(n * SURR_FS, np.nan) for k in ("amp", "ibi", "base")}
    for a, e in ok_runs:
        m = (beats["t"] >= a) & (beats["t"] < e)
        if m.sum() < 4:
            continue
        bt, ok_i = beats["t"][m], plaus[m]
        sl, gl = slice(a, e), slice(a * SURR_FS, e * SURR_FS)
        pa[sl] = np.interp(sec_t[sl], bt, beats["amp"][m])
        if ok_i.sum() >= 4:
            pr[sl] = np.interp(sec_t[sl], bt[ok_i], 60.0 / beats["ibi"][m][ok_i])
        for k in surr:
            v = beats[k][m]
            ok = np.isfinite(v) & (ok_i if k == "ibi" else True)
            if ok.sum() >= 4:
                y = np.interp(grid[gl], bt[ok], v[ok])
                surr[k][gl] = sosfiltfilt(SOS_RESP, y - y.mean())
    spo2 = s["spo2"].copy()
    spo2[(spo2 < QC_SPO2_VALID[0]) | (spo2 > QC_SPO2_VALID[1])] = np.nan
    out = {"n": n, "missing_s": missing, "flat_clip_s": flat_clip, "ppg_ok_s": good_s, "spo2": spo2,
           "beats": beats, "pa": pa,
           "pr": pd.Series(pr).rolling(5, center=True, min_periods=1).median().to_numpy()}
    for k, v in surr.items():
        r = pd.Series(v).rolling(10 * SURR_FS, center=True, min_periods=5 * SURR_FS).std().to_numpy()
        out[f"resp_{k}"] = r[SURR_FS // 2::SURR_FS][:n]
    return out


FS_DL = 25                        # PPG copy kept for the deep models (section 8.7): a watch's PPG rate
_SOS_DL = butter(2, (0.05, 8.0), btype="bandpass", fs=FS, output="sos")


def ppg_25hz(pleth: np.ndarray, rails=(0.0, 195.0)) -> np.ndarray:
    """Whole-night PPG at 25 Hz: gaps filled for filtering, then seconds without a clean signal set to NaN."""
    x = np.asarray(pleth, np.float64)
    xs = x.reshape(-1, FS)
    span = np.nanmax(np.where(np.isnan(xs), -np.inf, xs), 1) - np.nanmin(np.where(np.isnan(xs), np.inf, xs), 1)
    bad_s = np.isnan(xs).any(1) | (span <= 2) | (np.isin(xs, rails).mean(1) >= 0.25)
    ok = ~np.isnan(x)
    if ok.sum() < 2 * FS:
        return np.full(len(xs) * FS_DL, np.nan, np.float32)
    idx = np.arange(len(x))
    x = np.interp(idx, idx[ok], x[ok])
    y = resample_poly(sosfiltfilt(_SOS_DL, x - x.mean()), FS_DL, FS)[:len(xs) * FS_DL]
    y[np.repeat(bad_s, FS_DL)[:len(y)]] = np.nan
    return y.astype(np.float32)


E5_FS = 25                        # experiment E5 (section 10): the raw PPG at a watch's rate


def ppg_raw_at(pleth: np.ndarray, fs_new: int = E5_FS) -> np.ndarray:
    """Raw PPG resampled to fs_new with an anti-alias filter (resample_poly; 80 -> 25 Hz is 5/16), rounded and
    clipped to the stored 0-195 range like the original. Samples taken where the 80 Hz signal is missing stay
    missing, so the quality rules see the same gaps."""
    x = np.asarray(pleth, np.float64)
    n_s = len(x) // FS
    ok = ~np.isnan(x)
    if ok.sum() < 2 * FS:
        return np.full(n_s * fs_new, np.nan, np.float32)
    idx = np.arange(len(x))
    g = np.gcd(FS, fs_new)
    y = resample_poly(np.interp(idx, idx[ok], x[ok]), fs_new // g, FS // g)[:n_s * fs_new]
    y = np.clip(np.round(y), *PPG_RAILS)
    y[~ok[np.minimum(np.arange(len(y)) * FS // fs_new, len(x) - 1)]] = np.nan
    return y.astype(np.float32)


night = {}
for pid in tqdm(list(series), desc="wearable signals"):
    night[pid] = process_night(series[pid])
    night[pid]["event"], night[pid]["anomaly"] = series[pid]["event"], series[pid]["anomaly"]
    night[pid]["ppg25"] = ppg_25hz(series[pid]["pleth"])
    night[pid]["pleth_e5"] = ppg_raw_at(series[pid]["pleth"])
    del series[pid]["pleth"]
effort_raw = {pid: {k: series[pid].pop(k) for k in ("thorax", "abdomen")} for pid in series}   # E4 only
lab_raw = {pid: {**{k: series[pid].pop(k) for k in ("flow", "snore", "position")}, **effort_raw[pid]}
           for pid in series}                                                                   # section 14 only
del series
gc.collect()
PIDS = sorted(night)
print(len(PIDS), "patients; median beats per night:", int(np.median([len(v["beats"]["t"]) for v in night.values()])))

# %% [markdown]
# ## 4. Events, usable signals per subtype, and patient folds
# An event = consecutive seconds with the same `event` label. Each event's window (30 s before, the event,
# 45 s after) is checked: PPG missing <= 10 % of seconds, flat or clipped <= 10 %, implausible pulse
# intervals (outside 0.33-2.0 s) <= 20 %, SpO2 missing <= 10 %. Go / no-go: at least 100 usable events from
# at least 8 patients per apnea type.
#
# Patients are then split into 5 folds (`StratifiedGroupKFold`, seed 42, grouped by patient, stratified by
# apnea type). No patient is ever in both training and test data.

# %%
true_events = {pid: [(int(a), int(e), LABEL[v]) for a, e, v in runs(S["event"]) if v != "NONE"]
               for pid, S in night.items()}


def window(pid, on, off):
    return max(0, on - BASELINE_S), min(night[pid]["n"], off + RECOVERY_S)


def typing_qc(pid, on, off) -> dict:
    S = night[pid]
    w0, w1 = window(pid, on, off)
    b = S["beats"]
    ibi = b["ibi"][(b["t"] >= w0) & (b["t"] < w1)]
    ibi = ibi[np.isfinite(ibi)]
    implaus = ((ibi < QC_PULSE_INTERVAL_S[0]) | (ibi > QC_PULSE_INTERVAL_S[1])).mean() if len(ibi) else 1.0
    ppg = (S["missing_s"][w0:w1].mean() <= QC_MAX_PPG_MISSING
           and S["flat_clip_s"][w0:w1].mean() <= QC_MAX_PPG_FLAT_CLIPPED
           and implaus <= QC_MAX_IMPLAUSIBLE_BEATS)
    spo2 = np.isnan(S["spo2"][w0:w1]).mean() <= QC_MAX_SPO2_MISSING
    return {"usable_ppg": bool(ppg), "usable_spo2": bool(spo2), "usable": bool(ppg and spo2)}


expert = pd.DataFrame([{"patient_id": pid, "onset_s": a, "offset_s": e, "type": t, **typing_qc(pid, a, e)}
                       for pid, evs in true_events.items() for a, e, t in evs])
order = CLASSES + ["HYP"]
counts = expert.groupby("type").agg(events=("type", "size"), patients=("patient_id", "nunique"),
                                    usable_ppg=("usable_ppg", "sum"), usable_spo2=("usable_spo2", "sum"),
                                    usable_both=("usable", "sum")).reindex(order)
counts["patients_usable"] = expert[expert.usable].groupby("type")["patient_id"].nunique().reindex(order)
counts["go"] = ((counts.usable_both >= MIN_EVENTS) & (counts.patients_usable >= MIN_PATIENTS)).astype(object)
counts.loc["HYP", "go"] = "n/a (not typed)"
display(counts)
print("Go / no-go for three apnea classes:", "GO" if (counts.loc[CLASSES, "go"] == True).all() else "NO-GO")

apn = expert[expert.type.isin(CLASSES) & expert.usable].reset_index(drop=True)
fold_of = {}
for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                            .split(apn, apn["type"], groups=apn["patient_id"])):
    fold_of.update({p: k for p in apn["patient_id"].iloc[te].unique()})
for i, pid in enumerate(sorted(set(PIDS) - set(fold_of))):     # patients without usable apneas
    fold_of[pid] = i % 5
apn["fold"] = apn.patient_id.map(fold_of)
display(apn.pivot_table(index="fold", columns="type", values="onset_s", aggfunc="count")
        .reindex(columns=CLASSES).assign(patients=pd.Series(fold_of).value_counts().sort_index()))
pd.Series(fold_of, name="fold").rename_axis("patient_id").to_csv(OUT / "folds.csv")

# %% [markdown]
# ## 5. Stage 1 features: one row per second
# samsung.pdf: "detect a probable apnea/hypopnea event using respiratory modulation + SpO2 + cardiovascular
# response". All features are relative to the same patient's recent values (no labels used).
#
# | Family | Features |
# |---|---|
# | Respiratory modulation | log strength of PPG amplitude / interval / baseline modulation against its 3-min median; its minimum over 15 s around and 30 s ahead |
# | SpO2 | distance below the 5-min 90th percentile; drop from the last 60 s maximum to the next 45 s minimum; 20 s slope ahead |
# | Cardiovascular | pulse-rate rise in the next 45 s against the last 60 s; pulse-rate deviation; pulse-amplitude drop ahead (vasoconstriction) |
# | Signal availability | share of valid PPG and SpO2 seconds in +-30 s |
#
# SpO2 and pulse responses lag the breathing change by 20-40 s, so features look ahead. This is offline
# analysis of a recorded night, not a real-time alarm (project goal, scope).

# %%
def roll(x, w, how, center=False):
    r = pd.Series(x).rolling(w, center=center, min_periods=max(1, w // 4))
    return (r.quantile(how) if isinstance(how, float) else getattr(r, how)()).to_numpy()


def ahead(x, w, how):   # window [t, t + w)
    return roll(x[::-1], w, how)[::-1]


def lograt(a, b):
    with np.errstate(all="ignore"):
        return np.log((a + 1e-6) / (b + 1e-6))


def second_features(S) -> pd.DataFrame:
    f = {}
    for k in ("amp", "ibi", "base"):
        lr = lograt(S[f"resp_{k}"], roll(S[f"resp_{k}"], 180, "median", center=True))
        f[f"resp_{k}"] = lr
        f[f"resp_{k}_min15"] = roll(lr, 15, "min", center=True)
        f[f"resp_{k}_min30_ahead"] = ahead(lr, 30, "min")
    sp = S["spo2"]
    sp90 = roll(sp, 300, 0.9, center=True)
    f["spo2_below_p90"] = sp90 - sp
    f["spo2_drop_ahead"] = roll(sp, LOOKBACK_S, "max") - ahead(sp, LOOKAHEAD_S, "min")
    f["spo2_min_ahead_below_p90"] = sp90 - ahead(sp, LOOKAHEAD_S, "min")
    f["spo2_slope_ahead"] = np.r_[sp[20:], np.full(20, np.nan)] - sp
    pr, pa = S["pr"], S["pa"]
    f["pr_rise_ahead"] = ahead(pr, LOOKAHEAD_S, "max") - roll(pr, LOOKBACK_S, "median")
    f["pr_dev"] = roll(pr, 15, "median", center=True) - roll(pr, 300, "median", center=True)
    f["pa_drop_ahead"] = lograt(ahead(pa, LOOKAHEAD_S, "min"), roll(pa, LOOKBACK_S, "median"))
    f["pa_dev"] = lograt(roll(pa, 15, "median", center=True), roll(pa, 300, "median", center=True))
    f["ppg_valid_60"] = roll(S["ppg_ok_s"].astype(float), 61, "mean", center=True)
    f["spo2_valid_60"] = roll(np.isfinite(sp).astype(float), 61, "mean", center=True)
    return pd.DataFrame(f).astype(np.float32)


def stage1_table(desc="stage 1 features") -> pd.DataFrame:
    frames = []
    for pid in tqdm(PIDS, desc=desc):
        S = night[pid]
        d = second_features(S)
        d["patient_id"], d["t"], d["y"] = pid, np.arange(S["n"]), S["anomaly"]
        d["valid"] = S["ppg_ok_s"] | np.isfinite(S["spo2"])
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


F = stage1_table()
DET_FEATURES = [c for c in F.columns if c not in ("patient_id", "t", "y", "valid")]
print(f"{len(F):,} seconds, {F.y.mean():.1%} inside an event, {F.valid.mean():.1%} with PPG or SpO2;",
      len(DET_FEATURES), "Stage 1 features")

# %% [markdown]
# ## 6. Stage 2 features: one row per event
# samsung.pdf's Stage 2 logic: *respiratory modulation persists -> obstructive; disappears -> central;
# no effort first, then effort -> mixed*. Each event is compared with its own 30 s baseline:
#
# * respiratory modulation (PPG amplitude, interval, baseline) during the event vs before it, second half vs
#   first half (for mixed apnea), and recovery vs event;
# * pulse-rate change during and rise after the event, pulse-amplitude drop (vasoconstriction);
# * SpO2 baseline, drop, timing of the lowest value, desaturation slope, recovery.
#
# Added for central apneas (all label-free, from the same night only):
#
# * **flatness:** breathing modulation during the event against the patient's *whole night*, not only the
#   30 s before it, and the share of event seconds below half the baseline level;
# * **persistence:** the strongest and weakest of the three PPG breathing signals (any one that keeps
#   modulating suggests breathing effort, i.e. obstructive);
# * **periodicity:** central apneas in stroke patients often come in regular cycles (periodic breathing).
#   In the +-5 min around the event: autocorrelation peak and cycle length of SpO2, pulse rate and PPG
#   modulation, the number of >= 3 % SpO2 dips and how regular their spacing is.
#
# The plot checks Samsung's premise on the expert apneas before any model is trained.

# %%
def seg_std(y, t, a, b):
    m = (t >= a) & (t < b) & np.isfinite(y)
    return np.std(y[m]) if m.sum() >= 4 else np.nan


def seg_median(y, t, a, b):
    m = (t >= a) & (t < b) & np.isfinite(y)
    return np.median(y[m]) if m.any() else np.nan


def logratio(a, b):
    return float(np.log((a + 1e-6) / (b + 1e-6))) if np.isfinite(a) and np.isfinite(b) else np.nan


_feat_cache = {}
NIGHT_RESP_MED = {p: {k: np.nanmedian(S[f"resp_{k}"]) for k in ("amp", "ibi", "base")} for p, S in night.items()}


def nanstat(x, fn, *args):
    x = x[np.isfinite(x)]
    return float(fn(x, *args)) if len(x) else np.nan


def flatness(pid, on, off) -> dict:
    """Breathing modulation during the event against the patient's whole night and the baseline."""
    S, f = night[pid], {}
    for k in ("amp", "ibi", "base"):
        r = S[f"resp_{k}"]
        ev, bl = r[on:off], r[max(0, on - BASELINE_S):on]
        med_n, med_b = NIGHT_RESP_MED[pid][k], nanstat(bl, np.median)
        f[f"{k}_lvl_evt_vs_night"] = logratio(nanstat(ev, np.median), med_n)
        f[f"{k}_p10_evt_vs_night"] = logratio(nanstat(ev, np.percentile, 10), med_n)
        f[f"{k}_base_vs_night"] = logratio(med_b, med_n)
        ok = np.isfinite(ev)
        f[f"{k}_flat_frac"] = float((ev[ok] < 0.5 * med_b).mean()) if ok.any() and np.isfinite(med_b) else np.nan
    return f


def persistence(f: dict) -> dict:
    """Does any of the three PPG breathing signals keep modulating during the event (effort -> obstructive)?"""
    e = np.array([f[f"{k}_resp_evt_vs_base"] for k in ("amp", "ibi", "base")], float)
    late = np.array([f[f"{k}_resp_late_vs_early"] for k in ("amp", "ibi", "base")], float)
    has_e, has_l = np.isfinite(e).any(), np.isfinite(late).any()
    return {"resp_evt_max": np.nanmax(e) if has_e else np.nan, "resp_evt_min": np.nanmin(e) if has_e else np.nan,
            "resp_evt_mean": np.nanmean(e) if has_e else np.nan, "resp_late_max": np.nanmax(late) if has_l else np.nan}


def acf_peak(x, lo=20, hi=150):
    """Strongest autocorrelation at lags of 20-150 s (one periodic-breathing cycle) and its lag."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.mean() < 0.6 or len(x) < 2 * hi:
        return np.nan, np.nan
    idx = np.arange(len(x))
    x = np.interp(idx, idx[ok], x[ok])
    x = (x - np.convolve(x, np.ones(61) / 61, mode="same"))[30:-30]      # remove drift slower than 1 min
    x = (x - x.mean()) / (x.std() + 1e-9)
    n = len(x)
    ac = np.array([np.dot(x[:n - L], x[L:]) / (n - L) for L in range(lo, hi + 1)])
    return float(ac.max()), float(lo + ac.argmax())


def periodicity(pid, on, off, half=300) -> dict:
    """Periodic breathing in the +-5 min around the event: SpO2, pulse-rate and PPG-modulation cycles, and
    how many SpO2 dips (>= 3 %) occur and how regular their spacing is."""
    S = night[pid]
    c = (on + off) // 2
    a, b = max(0, c - half), min(S["n"], c + half)
    f = {}
    for name, x in (("spo2", S["spo2"][a:b]), ("pr", S["pr"][a:b]), ("respamp", np.log(S["resp_amp"][a:b] + 1e-6))):
        f[f"{name}_acf_peak"], f[f"{name}_acf_lag"] = acf_peak(x)
    sp = S["spo2"][a:b]
    f.update(dips_10min=np.nan, dip_interval_cv=np.nan, dip_interval_med=np.nan)
    if np.isfinite(sp).mean() > 0.6:
        dip = sp <= pd.Series(sp).rolling(61, min_periods=1).max().to_numpy() - 3
        starts = np.flatnonzero(dip[1:] & ~dip[:-1]) + 1
        iv = np.diff(starts)
        f["dips_10min"] = float(len(starts))
        if len(iv) >= 3:
            f["dip_interval_cv"] = float(iv.std() / iv.mean())
        if len(iv) >= 2:
            f["dip_interval_med"] = float(np.median(iv))
    return f


def event_features(pid, on_abs, off_abs) -> dict:
    key = (pid, on_abs, off_abs)
    if key in _feat_cache:
        return _feat_cache[key]
    S = night[pid]
    w0, w1 = window(pid, on_abs, off_abs)
    on, off = on_abs - w0, off_abs - w0
    mid = (on + off) / 2
    bm = (S["beats"]["t"] >= w0) & (S["beats"]["t"] < w1)
    b = {k: v[bm] for k, v in S["beats"].items()}
    b["t"] = b["t"] - w0
    f = {"duration_s": off - on}
    grid = np.arange(0, w1 - w0, 1 / SURR_FS)
    for name in ("amp", "ibi", "base"):
        ok = np.isfinite(b[name])
        if ok.sum() >= 4:
            y = np.interp(grid, b["t"][ok], b[name][ok])
            y = sosfiltfilt(SOS_RESP, y - y.mean())
        else:
            y = np.full_like(grid, np.nan)
        f[f"{name}_resp_evt_vs_base"] = logratio(seg_std(y, grid, on, off), seg_std(y, grid, 0, on))
        f[f"{name}_resp_late_vs_early"] = logratio(seg_std(y, grid, mid, off), seg_std(y, grid, on, mid))
        f[f"{name}_resp_rec_vs_evt"] = logratio(seg_std(y, grid, off, off + 15), seg_std(y, grid, on, off))
    t, ibi, amp = b["t"], b["ibi"], b["amp"]
    with np.errstate(divide="ignore"):
        pr = 60 / ibi
    pr_base = seg_median(pr, t, 0, on)
    rec = (t >= off) & (t < off + 30) & np.isfinite(pr)
    f["pr_evt_change"] = seg_median(pr, t, on, off) - pr_base
    f["pr_rise_after"] = (np.nanpercentile(pr[rec], 90) - pr_base) if rec.sum() >= 3 else np.nan
    amp_base = seg_median(amp, t, 0, on)
    f["amp_evt_vs_base"] = logratio(seg_median(amp, t, on, off), amp_base)
    rec_a = (t >= off) & (t < off + 30)
    f["amp_min_after_vs_base"] = logratio(np.nanpercentile(amp[rec_a], 10), amp_base) if rec_a.sum() >= 3 else np.nan
    sp = S["spo2"][w0:w1]
    base = np.nanmedian(sp[:on]) if np.isfinite(sp[:on]).any() else np.nan
    after = sp[on:]
    if np.isfinite(after).any() and np.isfinite(base):
        i = int(np.nanargmin(after))
        f.update(spo2_base=base, spo2_drop=base - after[i], spo2_nadir_after_offset_s=on + i - off,
                 spo2_desat_slope=(base - after[i]) / (i + 1), spo2_recovery=np.nanmax(after[i:]) - after[i])
    else:
        f.update(spo2_base=np.nan, spo2_drop=np.nan, spo2_nadir_after_offset_s=np.nan,
                 spo2_desat_slope=np.nan, spo2_recovery=np.nan)
    f.update(flatness(pid, on_abs, off_abs))
    f.update(persistence(f))
    f.update(periodicity(pid, on_abs, off_abs))
    _feat_cache[key] = f
    return f


Xa = pd.DataFrame([event_features(r.patient_id, r.onset_s, r.offset_s)
                   for r in tqdm(apn.itertuples(), total=len(apn), desc="stage 2 features (expert apneas)")])
TYP_FEATURES = list(Xa.columns)
ya, ga = apn["type"].to_numpy(), apn["patient_id"].to_numpy()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for j, (col, title) in enumerate([("amp_resp_evt_vs_base", "PPG respiratory modulation:\nduring event vs baseline"),
                                  ("amp_resp_late_vs_early", "PPG respiratory modulation:\nsecond half vs first half")]):
    ax[j].boxplot([Xa.loc[ya == c, col].dropna() for c in CLASSES], showfliers=False)
    ax[j].set_xticks(range(1, 4), CLASSES)
    ax[j].axhline(0, color="grey", lw=.8)
    ax[j].set_title(title)
    ax[j].set_ylabel("log ratio")
plt.suptitle("samsung.pdf premise: modulation persists in OA, disappears in CA, returns late in MA")
plt.tight_layout()
plt.savefig(OUT / "stage2_premise.png", dpi=110)
plt.show()

# %% [markdown]
# ## 7. Train both stages, patient-wise
# For each outer fold (held-out patients = test):
#
# **Stage 1**
# 1. A gradient-boosting model gives each second a probability of being inside an event; it is smoothed
#    (5 s median). Seconds above a threshold form events (gaps <= 3 s joined, events >= 10 s kept).
# 2. The threshold maximises event-level F1 on an inner split of the training patients (`GroupKFold`, 3).
#    That inner split also gives **out-of-fold detections on the training patients**.
#
# **Stage 2**, three variants, all applied to every test detection:
#
# * **Variant A (samsung.pdf, main):** every detection is a *suspected apnea*. The model outputs P(OA),
#   P(CA), P(MA). It is trained on the training patients' own **out-of-fold Stage 1 detections that overlap
#   an expert apnea**, labelled with that apnea's type. Training on expert-marked boundaries instead worked
#   well on expert boundaries but typed only 7 % of detected central apneas as central: detected events
#   start and end at different times, and the model had never seen such windows.
# * **Variant B (extension):** samsung.pdf also lists "normal breathing" training examples. This model is
#   trained on the training patients' own out-of-fold Stage 1 detections, labelled by the expert event they
#   overlap most: OA, CA, MA, or **NOT_APNEA** (a hypopnea or no event). Output: P(OA), P(CA), P(MA),
#   P(NOT_APNEA).
# * **Variant C (not-an-apnea gate that keeps central apneas):** a yes/no model (apnea vs hypopnea or no
#   event) trained on the same out-of-fold training detections, with the Stage 2 features plus Stage 1's
#   peak and mean probability over the detection. Each apnea type gets equal total weight, so the few
#   central apneas are not drowned out. Its threshold is the strictest one that, on an inner patient-wise
#   split of the training detections, still passes >= 90 % of central apneas and >= 75 % of obstructive and
#   mixed apneas. Detections that pass are typed by variant A's model; the rest -> NOT_APNEA.
#
# In all three, the **INDETERMINATE** threshold is chosen on an inner patient-wise split of the training data
# (highest macro-F1 on accepted events, keeping >= 70 % of them and >= 50 % of each class). A detection that
# fails the quality check -> INDETERMINATE (quality); top probability below the threshold -> INDETERMINATE
# (low confidence); otherwise the most probable class.
#
# **Reference (Stage 2 alone):** variant A's model applied to the test patients' expert event boundaries.
# This isolates the typing problem (project goal 5.1).

# %%
def det_model():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=SEED)


def typ_model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          class_weight="balanced", random_state=SEED)


def fit_det(pids):
    m = F.patient_id.isin(pids) & F.valid & (F.t % TRAIN_STRIDE == 0)
    return det_model().fit(F.loc[m, DET_FEATURES].to_numpy(), F.loc[m, "y"].to_numpy())


def predict_det(model, pids) -> dict:
    out = {}
    for pid in pids:
        m = (F.patient_id == pid).to_numpy()
        p = model.predict_proba(F.loc[m, DET_FEATURES].to_numpy())[:, 1]
        p[~F.loc[m, "valid"].to_numpy()] = 0.0
        out[pid] = pd.Series(p).rolling(SMOOTH_S, center=True, min_periods=1).median().to_numpy()
    return out


def segments(p, tau):
    merged = []
    for a, e in seg_runs(p >= tau):
        if merged and a - merged[-1][1] <= MERGE_GAP_S:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((a, e))
    return [(a, e) for a, e in merged if e - a >= MIN_EVENT_S]


def overlap(A, B):
    A, B = np.asarray(A, float).reshape(-1, 2), np.asarray(B, float).reshape(-1, 2)
    return np.clip(np.minimum(A[:, None, 1], B[None, :, 1]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)


def event_scores(prob: dict, tau: float) -> dict:
    n_true = hit = n_det = good = 0
    for pid, p in prob.items():
        ov = overlap([(a, e) for a, e, _ in true_events[pid]], segments(p, tau)) > 0
        n_true, hit = n_true + ov.shape[0], hit + ov.any(axis=1).sum()
        n_det, good = n_det + ov.shape[1], good + ov.any(axis=0).sum()
    sens, prec = hit / max(n_true, 1), good / max(n_det, 1)
    return {"sensitivity": sens, "precision": prec, "f1": 2 * sens * prec / max(sens + prec, 1e-9)}


def label_detections(pid, segs) -> list:
    """Each detection gets the type of the expert event it overlaps most (or NONE) and a quality check."""
    tru = true_events[pid]
    ov = overlap([(a, e) for a, e, _ in tru], segs)
    rows = []
    for j, (a, e) in enumerate(segs):
        best = int(ov[:, j].argmax()) if ov.size and ov[:, j].max() > 0 else -1
        truth = tru[best][2] if best >= 0 else "NONE"
        rows.append({"patient_id": pid, "onset_s": a, "offset_s": e, "truth": truth,
                     "target": truth if truth in CLASSES else NOT_APNEA, **typing_qc(pid, a, e)})
    return rows


def proba(model, X, classes):
    p = np.zeros((len(X), len(classes)))
    p[:, [classes.index(c) for c in model.classes_]] = model.predict_proba(X)
    return p


def choose_tau(p, yt, classes):
    best = (TAU_GRID[0], -1.0)
    for tau in TAU_GRID:
        keep = p.max(axis=1) >= tau
        cls_cov = min(keep[yt == c].mean() if (yt == c).any() else 1.0 for c in classes)
        if keep.mean() >= MIN_COVERAGE and cls_cov >= MIN_CLASS_COVERAGE:
            f1 = f1_score(yt[keep], np.array(classes)[p[keep].argmax(axis=1)], labels=classes,
                          average="macro", zero_division=0)
            if f1 > best[1]:
                best = (tau, f1)
    return best[0]


def fit_stage2(X, y, g, classes, model_fn=None):
    """Model on all training rows + indeterminate threshold from an inner patient-wise split."""
    model_fn = model_fn or typ_model
    p_in = np.zeros((len(X), len(classes)))
    for itr, iva in StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(X, y, g):
        p_in[iva] = proba(model_fn().fit(X.iloc[itr], y[itr]), X.iloc[iva], classes)
    return model_fn().fit(X, y), choose_tau(p_in, y, classes)


def decide(model, X, tau, classes):
    p = proba(model, X, classes)
    return p, np.where(p.max(axis=1) >= tau, np.array(classes)[p.argmax(axis=1)], "INDETERMINATE")


def s1_summary(p, a, e) -> dict:
    seg = p[a:e]
    return {"s1_prob_max": float(seg.max()), "s1_prob_mean": float(seg.mean())}


def gate_model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=SEED)


def gate_weights(target: np.ndarray) -> np.ndarray:
    """Equal total weight for OA, CA, MA and NOT_APNEA, so central apneas count as much as the others."""
    counts = pd.Series(target).value_counts()
    return np.array([len(target) / (len(counts) * counts[t]) for t in target])


def choose_gate(p_apnea, target):
    """Strictest threshold that still passes the required share of each apnea type."""
    best = 0.0
    for g in GATE_GRID:
        keep = p_apnea >= g
        if all(keep[target == c].mean() >= GATE_MIN_KEEP[c] for c in CLASSES if (target == c).any()):
            best = g
    return best


def fit_gate(X, target, groups):
    y, w = np.isin(target, CLASSES), gate_weights(target)
    p_in = np.zeros(len(X))
    for itr, iva in StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(X, target, groups):
        m = gate_model().fit(X.iloc[itr], y[itr], sample_weight=w[itr])
        p_in[iva] = m.predict_proba(X.iloc[iva])[:, list(m.classes_).index(True)]
    return gate_model().fit(X, y, sample_weight=w), choose_gate(p_in, target)


def run_two_stage(X_expert, verbose=True) -> dict:
    """Both stages for every outer fold, on the current `night`, `F` and event features. Also types the
    test patients' expert apneas (rows of X_expert) with variant A's model (Stage 2 alone)."""
    prob, det_tau, s2_tau, ref_tau, gate_tau = {}, {}, {}, {}, {}
    test_dets = []
    ref_decision = np.empty(len(apn), object)
    for k in range(5):
        train_p = [p for p in PIDS if fold_of[p] != k]
        test_p = [p for p in PIDS if fold_of[p] == k]

        # Stage 1: inner out-of-fold probabilities on training patients -> threshold; then the test patients
        inner_prob = {}
        for itr, iva in GroupKFold(n_splits=3).split(train_p, groups=train_p):
            inner_prob.update(predict_det(fit_det([train_p[i] for i in itr]), [train_p[i] for i in iva]))
        det_tau[k] = max(DET_TAU_GRID, key=lambda t: event_scores(inner_prob, t)["f1"])
        prob.update(predict_det(fit_det(train_p), test_p))

        # Stage 2 training data: the training patients' own (out-of-fold) Stage 1 detections, so Stage 2 learns
        # on the same kind of event boundaries it will see on new patients
        trd = pd.DataFrame([r for p in train_p for r in label_detections(p, segments(inner_prob[p], det_tau[k]))])
        trd = trd[trd.usable].reset_index(drop=True)
        Xtr = pd.DataFrame([event_features(r.patient_id, r.onset_s, r.offset_s) for r in trd.itertuples()],
                           columns=TYP_FEATURES)

        # Variant A (samsung.pdf): OA / CA / MA model trained on the detections that are apneas.
        # Also the reference "Stage 2 alone" on the test patients' expert boundaries.
        tr = (apn.fold != k).to_numpy()
        is_ap = trd.target.isin(CLASSES).to_numpy()
        model_a, ref_tau[k] = fit_stage2(Xtr[is_ap].reset_index(drop=True), trd.target.to_numpy()[is_ap],
                                         trd.patient_id.to_numpy()[is_ap], CLASSES)
        ref_decision[~tr] = decide(model_a, X_expert[~tr], ref_tau[k], CLASSES)[1]

        # Variant B: the same detections, all of them, with NOT_APNEA as a fourth class
        model_b, s2_tau[k] = fit_stage2(Xtr, trd.target.to_numpy(), trd.patient_id.to_numpy(), S2_CLASSES)

        # Variant C: apnea / not-an-apnea gate on the same training detections (+ Stage 1 probability summary)
        Xtr_g = pd.concat([Xtr, pd.DataFrame([s1_summary(inner_prob[r.patient_id], r.onset_s, r.offset_s)
                                              for r in trd.itertuples()])], axis=1)
        gate, gate_tau[k] = fit_gate(Xtr_g, trd.target.to_numpy(), trd.patient_id.to_numpy())

        # Test patients: Stage 1 detections -> Stage 2 (both variants)
        ted = pd.DataFrame([r for p in test_p for r in label_detections(p, segments(prob[p], det_tau[k]))])
        ted["fold"] = k
        u = ted.usable.to_numpy()
        Xte = pd.DataFrame([event_features(r.patient_id, r.onset_s, r.offset_s) for r in ted[u].itertuples()],
                           columns=TYP_FEATURES)
        for var, model, tau, classes in (("A", model_a, ref_tau[k], CLASSES), ("B", model_b, s2_tau[k], S2_CLASSES)):
            ted[f"decision_{var}"], ted[f"reason_{var}"] = "INDETERMINATE", "quality"
            for c in classes:
                ted[f"P_{var}({c})"] = np.nan
            if u.any():
                p2, dec = decide(model, Xte, tau, classes)
                ted.loc[u, [f"P_{var}({c})" for c in classes]] = p2
                ted.loc[u, f"decision_{var}"] = dec
                ted.loc[u, f"reason_{var}"] = np.where(dec == "INDETERMINATE", "low_confidence", "")
        ted["decision_C"], ted["reason_C"], ted["P_C(apnea)"] = "INDETERMINATE", "quality", np.nan
        if u.any():
            Xte_g = pd.concat([Xte, pd.DataFrame([s1_summary(prob[r.patient_id], r.onset_s, r.offset_s)
                                                  for r in ted[u].itertuples()])], axis=1)
            pg = gate.predict_proba(Xte_g)[:, list(gate.classes_).index(True)]
            passed = pg >= gate_tau[k]
            dec_c = np.where(passed, ted.loc[u, "decision_A"].to_numpy(), NOT_APNEA)
            ted.loc[u, "P_C(apnea)"] = pg
            ted.loc[u, "decision_C"] = dec_c
            ted.loc[u, "reason_C"] = np.where(~passed, "gate", np.where(dec_c == "INDETERMINATE", "low_confidence", ""))
        test_dets.append(ted)

        s = event_scores({p: prob[p] for p in test_p}, det_tau[k])
        if verbose:
            print(f"fold {k}: {len(test_p):2d} test patients | Stage 1 threshold {det_tau[k]:.3f}, sensitivity "
                  f"{s['sensitivity']:.2f}, precision {s['precision']:.2f} | Stage 2 indeterminate below "
                  f"A {ref_tau[k]:.2f}, B {s2_tau[k]:.2f} | gate threshold {gate_tau[k]:.2f} "
                  f"({len(trd)} training detections)")
    return {"prob": prob, "det_tau": det_tau, "s2_tau": s2_tau, "ref_tau": ref_tau, "gate_tau": gate_tau,
            "dets": pd.concat(test_dets, ignore_index=True), "ref_decision": ref_decision}


two_stage = run_two_stage(Xa)
prob, det_tau, s2_tau, ref_tau, gate_tau, dets = (two_stage[k] for k in ("prob", "det_tau", "s2_tau", "ref_tau",
                                                                         "gate_tau", "dets"))
apn["decision"] = two_stage["ref_decision"]
detected = {p: [(a, e) for a, e in zip(dets.onset_s[dets.patient_id == p], dets.offset_s[dets.patient_id == p])]
            for p in PIDS}
dets.to_csv(OUT / "detections_two_stage.csv", index=False)

# %% [markdown]
# ## 8. Results on held-out patients
# ### 8.1 Stage 1: detection

# %%
v = F.valid.to_numpy()
p_all = np.concatenate([prob[p] for p in PIDS])
print(f"Per-second AUROC (seconds with PPG or SpO2): {roc_auc_score(F.y.to_numpy()[v], p_all[v]):.3f}")
hits = pd.DataFrame([{"type": t, "detected": bool(h)} for p in PIDS
                     for (a, e, t), h in zip(true_events[p],
                                             (overlap([(a, e) for a, e, _ in true_events[p]], detected[p]) > 0)
                                             .any(axis=1) if detected[p] else np.zeros(len(true_events[p]), bool))])
sens, prec = hits.detected.mean(), (dets.truth != "NONE").mean()
print(f"Event level: sensitivity {sens:.3f} ({hits.detected.sum()}/{len(hits)} expert events found), precision "
      f"{prec:.3f} ({(dets.truth != 'NONE').sum()}/{len(dets)} detections overlap an expert event), "
      f"F1 {2 * sens * prec / (sens + prec):.3f}")
display(hits.groupby("type")["detected"].agg(events="size", found="sum", sensitivity="mean")
        .reindex(order).round(3))

pid = max(PIDS, key=lambda p: len(true_events[p]) / night[p]["n"])     # most severe patient
S = night[pid]
t0 = max(0, true_events[pid][len(true_events[pid]) // 2][0] - 120)
sl = slice(t0, t0 + 600)
tt = np.arange(S["n"])[sl] / 60
colors = {"OA": "tab:orange", "CA": "tab:blue", "MA": "tab:purple", "HYP": "tab:green"}
fig, ax = plt.subplots(4, 1, figsize=(14, 8), sharex=True)
for x, key, lab in [(ax[0], "resp_amp", "PPG resp.\nmodulation"), (ax[1], "spo2", "SpO2 (%)"),
                    (ax[2], "pr", "pulse rate")]:
    x.plot(tt, S[key][sl], lw=1)
    x.set_ylabel(lab)
ax[3].plot(tt, prob[pid][sl], lw=1, color="k")
ax[3].axhline(det_tau[fold_of[pid]], ls="--", color="grey")
ax[3].set_ylabel("Stage 1 prob.")
for a, e, t in true_events[pid]:
    if a < sl.stop and e > sl.start:
        for x in ax[:3]:
            x.axvspan(a / 60, e / 60, color=colors[t], alpha=.25, lw=0)
for r in dets[dets.patient_id == pid].itertuples():
    if r.onset_s < sl.stop and r.offset_s > sl.start:
        ax[3].axvspan(r.onset_s / 60, r.offset_s / 60, color=colors.get(r.decision_C, "lightgrey"), alpha=.35, lw=0)
        ax[3].text((r.onset_s + r.offset_s) / 120, 0.92, r.decision_C.replace("INDETERMINATE", "IND")
                   .replace(NOT_APNEA, "not apnea"),
                   ha="center", fontsize=7)
ax[3].set_xlabel("minutes from start of recording")
ax[0].set_title(f"{pid}: top 3 = expert events (orange OA, blue CA, purple MA, green HYP); "
                "bottom = Stage 1 detections coloured by the variant C output")
plt.tight_layout()
plt.savefig(OUT / "two_stage_example.png", dpi=110)
plt.show()

# %% [markdown]
# ### 8.2 Stage 2: classifying the detected events
# Rows: what each detection really is (the expert event it overlaps most). Columns: the Stage 2 output.
# Variant A has no "not an apnea" answer, so hypopneas and false alarms can only be typed or withheld.
# First, what variant C's gate lets through (usable detections of held-out patients): it should pass most
# apneas, central ones above all, and stop most hypopneas and false alarms.

# %%
gd = dets[dets.usable].copy()
gd["passed_gate"] = gd["P_C(apnea)"] >= gd.fold.map(gate_tau)
display(gd.groupby("truth")["passed_gate"].agg(detections="size", passed="sum", share_passed="mean")
        .reindex(CLASSES + ["HYP", "NONE"]).round(3))

is_apnea = dets.truth.isin(CLASSES)
n_apnea_total = sum(t in CLASSES for p in PIDS for *_, t in true_events[p])
out_cols = CLASSES + [NOT_APNEA, "INDET (quality)", "INDET (low confidence)"]
summary = {"Stage 2 alone (expert boundaries)": {
    "apneas given a type": f"{(apn.decision != 'INDETERMINATE').mean():.1%} of {len(apn)} usable",
    "macro-F1 on typed apneas": round(f1_score(apn.type[apn.decision != "INDETERMINATE"],
                                               apn.decision[apn.decision != "INDETERMINATE"],
                                               labels=CLASSES, average="macro"), 3),
    "apneas detected and correctly typed": "n/a (expert boundaries)",
    "hypopneas / false alarms not typed as apnea": "n/a",
    "apnea calls that are hypopneas / false alarms": "n/a"}}
for var, title in (("A", "Variant A (samsung.pdf): every detection is a suspected apnea"),
                   ("B", "Variant B: Stage 2 can also answer NOT_APNEA"),
                   ("C", "Variant C: not-an-apnea gate that keeps central apneas, then variant A typing")):
    dec, why = dets[f"decision_{var}"], dets[f"reason_{var}"]
    output = np.where(dec != "INDETERMINATE", dec, "INDET (" + why.str.replace("_", " ") + ")")
    print(title)
    display(pd.crosstab(pd.Categorical(dets.truth, CLASSES + ["HYP", "NONE"]), pd.Categorical(output, out_cols),
                        rownames=["detection is really"], colnames=["Stage 2 output"], dropna=False))
    typed = dec.isin(CLASSES)
    correct = (is_apnea & (dec == dets.truth)).sum()
    summary[f"Stage 1 -> Stage 2, variant {var}"] = {
        "apneas given a type": f"{typed[is_apnea].mean():.1%} of {is_apnea.sum()} detected apneas",
        "macro-F1 on typed apneas": round(f1_score(dets.truth[is_apnea & typed], dec[is_apnea & typed],
                                                   labels=CLASSES, average="macro"), 3),
        "apneas detected and correctly typed": f"{correct / n_apnea_total:.1%} of {n_apnea_total}",
        "hypopneas / false alarms not typed as apnea": f"{(~typed[~is_apnea]).mean():.1%} of {(~is_apnea).sum()}",
        "apnea calls that are hypopneas / false alarms": f"{(typed & ~is_apnea).sum() / max(typed.sum(), 1):.1%} "
                                                         f"of {typed.sum()}"}
display(pd.DataFrame(summary).T)

# %% [markdown]
# ### 8.3 Probabilistic output, as proposed in samsung.pdf
# samsung.pdf suggests outputs such as *P(Obstructive) = 0.87, P(Central) = 0.09, P(Indeterminate) = 0.04*
# rather than a hard answer. Below, a few held-out detections with variant A's probabilities and decision,
# variant B's probability that the detection is not an apnea at all, and variant C's gate probability that it
# is an apnea.

# %%
show = dets[dets.usable].sample(frac=1, random_state=SEED).groupby("truth").head(2).sort_values("truth")
show = show.rename(columns={"P_A(OA)": "P(Obstructive)", "P_A(CA)": "P(Central)", "P_A(MA)": "P(Mixed)",
                            "P_B(NOT_APNEA)": "P_B(not apnea)"})
display(show[["patient_id", "onset_s", "offset_s", "truth", "P(Obstructive)", "P(Central)", "P(Mixed)",
              "decision_A", "P_B(not apnea)", "decision_B", "P_C(apnea)", "decision_C"]].round(2).reset_index(drop=True))

# %% [markdown]
# ### 8.4 Model comparison on expert-marked apneas (OSASUD Classification Plan, M1 vs M2)
# The plan's protocol: start from events a clinician has marked, train and test on the same 5 patient folds,
# and report accuracy next to balanced accuracy, macro-F1 and the recall of each subtype. First every usable
# apnea gets a subtype; then the model may answer INDETERMINATE (threshold chosen on training patients).
#
# * **M1 Random Forest** (500 trees, balanced class weights) against **M2 gradient boosting** (the model above).
# * Each with the current features and with the plan's **phase thirds** (section 5 of the plan): breathing
#   modulation in the first, middle and last third of the event (each against the 30 s baseline) and
#   last-vs-first and middle-vs-first, for the three PPG breathing signals. A mixed apnea should start flat
#   like a central one and regain modulation late, like an obstructive one.
#
# This comparison does not change the pipeline above.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support


def rf_model():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)


def thirds_features(pid, on_abs, off_abs) -> dict:
    """Breathing modulation in the first, middle and last third of the event (plan, section 5)."""
    S = night[pid]
    w0, w1 = window(pid, on_abs, off_abs)
    on, off = on_abs - w0, off_abs - w0
    cut = np.linspace(on, off, 4)
    bm = (S["beats"]["t"] >= w0) & (S["beats"]["t"] < w1)
    t = S["beats"]["t"][bm] - w0
    grid = np.arange(0, w1 - w0, 1 / SURR_FS)
    f, late_vs_early, first_vs_base = {}, [], []
    for k in ("amp", "ibi", "base"):
        v = S["beats"][k][bm]
        ok = np.isfinite(v)
        if ok.sum() >= 4:
            y = np.interp(grid, t[ok], v[ok])
            y = sosfiltfilt(SOS_RESP, y - y.mean())
        else:
            y = np.full_like(grid, np.nan)
        base = seg_std(y, grid, 0, on)
        s = [seg_std(y, grid, cut[i], cut[i + 1]) for i in range(3)]
        for i, name in enumerate(("t1", "t2", "t3")):
            f[f"{k}_{name}_vs_base"] = logratio(s[i], base)
        f[f"{k}_t3_vs_t1"], f[f"{k}_t2_vs_t1"] = logratio(s[2], s[0]), logratio(s[1], s[0])
        late_vs_early.append(f[f"{k}_t3_vs_t1"])
        first_vs_base.append(f[f"{k}_t1_vs_base"])
    lve, fvb = np.array(late_vs_early, float), np.array(first_vs_base, float)
    f["thirds_t3_vs_t1_max"] = np.nanmax(lve) if np.isfinite(lve).any() else np.nan
    f["thirds_t3_vs_t1_mean"] = np.nanmean(lve) if np.isfinite(lve).any() else np.nan
    f["thirds_t1_vs_base_min"] = np.nanmin(fvb) if np.isfinite(fvb).any() else np.nan
    return f


def cross_validate(X, model_fn=typ_model):
    """Same 5 patient folds: a subtype for every apnea, and the same with INDETERMINATE allowed."""
    every, withheld = np.empty(len(apn), object), np.empty(len(apn), object)
    for k in range(5):
        tr = (apn.fold != k).to_numpy()
        model, tau = fit_stage2(X[tr].reset_index(drop=True), ya[tr], ga[tr], CLASSES, model_fn)
        p = proba(model, X[~tr], CLASSES)
        every[~tr] = np.array(CLASSES)[p.argmax(1)]
        withheld[~tr] = np.where(p.max(1) >= tau, every[~tr], "INDETERMINATE")
    return every, withheld


def typing_summary(every, withheld) -> dict:
    _, rec, _, _ = precision_recall_fscore_support(ya, every, labels=CLASSES, zero_division=0)
    prec_ma = precision_recall_fscore_support(ya, every, labels=["MA"], zero_division=0)[0][0]
    typed = withheld != "INDETERMINATE"
    return {"accuracy": (every == ya).mean(), "balanced accuracy": balanced_accuracy_score(ya, every),
            "macro-F1": f1_score(ya, every, labels=CLASSES, average="macro"),
            "recall OA": rec[0], "recall CA": rec[1], "recall MA": rec[2], "precision MA": prec_ma,
            "coverage (with indeterminate)": typed.mean(),
            "macro-F1 on typed": f1_score(ya[typed], withheld[typed], labels=CLASSES, average="macro")}


Xt = pd.DataFrame([thirds_features(r.patient_id, r.onset_s, r.offset_s) for r in apn.itertuples()])
feature_sets = {"current features": Xa, "+ phase thirds": pd.concat([Xa, Xt], axis=1)}
models = {"M1 Random Forest": rf_model, "M2 gradient boosting": typ_model}
always_oa = (ya == "OA").mean()
rows = []
for mname, mfn in models.items():
    for fname, X in feature_sets.items():
        rows.append({"model": mname, "features": fname, **typing_summary(*cross_validate(X, mfn))})
comparison = pd.DataFrame(rows).set_index(["model", "features"]).round(3)
comparison.to_csv(OUT / "model_comparison_expert_events.csv")
print(f"{len(apn)} usable expert apneas; always answering obstructive: accuracy {always_oa:.3f}, "
      f"balanced accuracy 0.333. Plan target: >= 0.80 on every metric, coverage >= 0.70.")
display(comparison)

# %% [markdown]
# ### 8.5 Signal baselines E1 and E2 (`implementation plan.md`): does PPG add anything over SpO2?
# The same typing model (M2 gradient boosting) on the same expert-marked apneas and folds; only the inputs change.
#
# * **E1 SpO2 only:** SpO2 baseline, drop, nadir timing, desaturation slope and recovery, and the SpO2
#   periodicity features (autocorrelation, number and spacing of >= 3 % dips).
# * **E2 PPG only:** everything derived from the finger PPG: the three breathing-modulation signals (event vs
#   baseline, halves, recovery, flatness, persistence), pulse rate and pulse amplitude, and their periodicity.
#   Pulse rate here comes from the PPG beats, not from the oximeter.
# * **E3 PPG + SpO2:** all features (the model above).
#
# Event duration comes from the expert's annotation, not from a signal, so every set keeps it. The 95 %
# confidence intervals of the differences resample *patients* (1,000 times), because events from one night are
# not independent. Stage 1 is not changed here.

# %%
SPO2_FEATURES = [c for c in TYP_FEATURES if c.startswith(("spo2_", "dip"))]
PPG_FEATURES = [c for c in TYP_FEATURES if c not in SPO2_FEATURES and c != "duration_s"]
signal_sets = {"E1 SpO2 only": ["duration_s"] + SPO2_FEATURES,
               "E2 PPG only": ["duration_s"] + PPG_FEATURES,
               "E3 PPG + SpO2": TYP_FEATURES}
print({k: len(v) for k, v in signal_sets.items()}, "features")
signal_pred = {name: cross_validate(Xa[cols]) for name, cols in signal_sets.items()}
baselines = pd.DataFrame([{"experiment": name, **typing_summary(*pred)} for name, pred in signal_pred.items()]
                         ).set_index("experiment").round(3)
baselines.to_csv(OUT / "signal_baselines_expert_events.csv")
display(baselines)

rng = np.random.default_rng(SEED)
pat_rows = {p: np.flatnonzero(ga == p) for p in PIDS if (ga == p).any()}
boot = {f"E3 - {e}": [] for e in ("E1", "E2")}
for _ in range(1000):
    idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
    if len(np.unique(ya[idx])) < 3:
        continue
    score = {name: (balanced_accuracy_score(ya[idx], pred[0][idx]),
                    f1_score(ya[idx], pred[0][idx], labels=CLASSES, average="macro"))
             for name, pred in signal_pred.items()}
    for e, name in (("E1", "E1 SpO2 only"), ("E2", "E2 PPG only")):
        boot[f"E3 - {e}"].append(np.subtract(score["E3 PPG + SpO2"], score[name]))
diff = pd.DataFrame({k: {f"{m} difference": f"{np.mean(v, 0)[i]:+.3f} [{np.percentile(v, 2.5, 0)[i]:+.3f}, "
                                            f"{np.percentile(v, 97.5, 0)[i]:+.3f}]"
                         for i, m in enumerate(("balanced accuracy", "macro-F1"))}
                     for k, v in ((k, np.array(v)) for k, v in boot.items())}).T
diff.to_csv(OUT / "signal_baselines_bootstrap.csv")
display(diff)

# %% [markdown]
# ### 8.6 E7: obstructive vs central only (`implementation plan.md`)
# Mixed apneas are left out and a typing model is trained on obstructive and central apneas only (same inputs,
# folds and model settings as E3). This shows how much of the difficulty comes from the mixed class. The same
# obstructive and central apneas are scored three ways:
#
# * the 3-class model as it is: answering "mixed" counts as wrong;
# * the 3-class model with the mixed option removed: the larger of P(OA) and P(CA);
# * **E7:** a 2-class model trained without mixed apneas (also with INDETERMINATE allowed).
#
# AUC: how well P(central) ranks central above obstructive apneas, whatever the threshold. The 95 % interval
# for E7 against the 3-class model with the mixed option removed resamples patients (1,000 times).

# %%
from sklearn.metrics import roc_auc_score

BIN = ["OA", "CA"]
oc = np.isin(ya, BIN)                                   # obstructive and central apneas only
p3 = np.zeros((len(apn), len(CLASSES)))
p2 = np.zeros((len(apn), len(BIN)))
withheld2 = np.empty(len(apn), object)
for k in range(5):
    tr, te = (apn.fold != k).to_numpy(), (apn.fold == k).to_numpy()
    p3[te] = proba(typ_model().fit(Xa[tr], ya[tr]), Xa[te], CLASSES)        # 3-class model (E3 above)
    trb = tr & oc
    m2, tau2 = fit_stage2(Xa[trb].reset_index(drop=True), ya[trb], ga[trb], BIN)
    p2[te] = proba(m2, Xa[te], BIN)
    withheld2[te] = np.where(p2[te].max(1) >= tau2, np.array(BIN)[p2[te].argmax(1)], "INDETERMINATE")

yb, gb = ya[oc], ga[oc]
p3b, p2b, withheld2 = p3[oc], p2[oc], withheld2[oc]
pca_3 = p3b[:, 1] / (p3b[:, 0] + p3b[:, 1] + 1e-12)          # P(CA) once the mixed option is removed
ways = {"3-class model, answering mixed counts as wrong": (np.array(CLASSES)[p3b.argmax(1)], pca_3),
        "3-class model, mixed option removed": (np.where(pca_3 >= 0.5, "CA", "OA"), pca_3),
        "E7: 2-class model trained without mixed apneas": (np.array(BIN)[p2b.argmax(1)], p2b[:, 1])}


def binary_scores(y, pred, p_ca) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=BIN, zero_division=0)
    return {"accuracy": (pred == y).mean(), "balanced accuracy": r.mean(), "recall OA": r[0], "recall CA": r[1],
            "precision CA": p[1], "F1 CA": f[1], "macro-F1": f.mean(), "AUC (CA vs OA)": roc_auc_score(y == "CA", p_ca)}


e7 = pd.DataFrame([{"scoring": name, **binary_scores(yb, pred, pca)} for name, (pred, pca) in ways.items()]
                  ).set_index("scoring")
typed2 = withheld2 != "INDETERMINATE"
e7["coverage (with indeterminate)"] = [np.nan, np.nan, typed2.mean()]
e7["macro-F1 on typed"] = [np.nan, np.nan, f1_score(yb[typed2], withheld2[typed2], labels=BIN, average="macro")]
e7 = e7.round(3)
e7.to_csv(OUT / "e7_obstructive_vs_central.csv")
print(f"{oc.sum()} obstructive and central apneas ({(yb == 'OA').sum()} OA, {(yb == 'CA').sum()} CA) from "
      f"{len(np.unique(gb))} patients; always answering obstructive: accuracy {(yb == 'OA').mean():.3f}, "
      f"balanced accuracy 0.500.")
display(e7)

rng = np.random.default_rng(SEED)
pat_rows_b = {p: np.flatnonzero(gb == p) for p in np.unique(gb)}     # rows of the OA/CA subset (not pat_rows)
pred_removed, pred_e7 = ways["3-class model, mixed option removed"][0], ways["E7: 2-class model trained without mixed apneas"][0]
boot = []
for _ in range(1000):
    idx = np.concatenate([pat_rows_b[p] for p in rng.choice(list(pat_rows_b), len(pat_rows_b))])
    if len(np.unique(yb[idx])) < 2:
        continue
    r_e7 = precision_recall_fscore_support(yb[idx], pred_e7[idx], labels=BIN, zero_division=0)[1]
    r_3 = precision_recall_fscore_support(yb[idx], pred_removed[idx], labels=BIN, zero_division=0)[1]
    boot.append([r_e7.mean() - r_3.mean(), r_e7[1] - r_3[1]])
boot = np.array(boot)
e7_diff = pd.DataFrame({"mean": boot.mean(0), "95% CI low": np.percentile(boot, 2.5, 0),
                        "95% CI high": np.percentile(boot, 97.5, 0)},
                       index=["balanced accuracy", "recall CA"]).round(3)
e7_diff.index.name = "E7 minus 3-class model with mixed option removed"
e7_diff.to_csv(OUT / "e7_bootstrap.csv")
display(e7_diff)

# %% [markdown]
# ### 8.7 Deep models M3-M6 (OSASUD Classification Plan, section 6)
# The plan's main comparison: **M5** (CNN-BiLSTM + attention) and **M6** (phase-aware CNN-BiLSTM + attention) get
# the same signals and the same training budget; only M6 receives explicit phase information. Question: does M6
# find more mixed apneas *without more false mixed predictions*?
#
# * **Input (all models):** the same 165 s window for every apnea, 30 s before onset to 135 s after it (the
#   longest event, 90 s, plus 45 s recovery): PPG at 25 Hz (a watch's rate; robust-scaled per window), SpO2
#   relative to its baseline, and a PPG-valid mask. The window is the same length for every event and continues
#   with real signal after the event, so it does not reveal where the event ends.
# * **M3** 1D CNN; **M4** CNN-BiLSTM; **M5** CNN-BiLSTM + attention. All share the same convolutional front end
#   (25 Hz in, one vector per second out).
# * **M6** = M5 plus the phase of every second (baseline, first / middle / last third of the event, recovery,
#   after), appended to the LSTM input, and attention that pools each phase separately, so the classifier can
#   compare how the signals change from phase to phase (the plan's mixed-apnea idea: no effort first, effort later).
# * **Control, M5 + event mask:** M5 plus a single "inside the event" channel. It knows where the event starts and
#   ends (and so its length) but gets no thirds and no per-phase pooling. M6 against this control shows whether
#   the *phase structure* helps, or only knowing the event boundaries.
#
# **Training budget, identical for every model:** weighted cross-entropy, AdamW (weight decay 0.01), batch 32,
# mild noise and amplitude scaling of the PPG, at most 100 epochs, early stopping with patience 10 on validation
# macro-F1. Inside each training fold one fifth of the patients are validation patients: they choose the epoch,
# the settings (learning rate 1e-3 or 3e-4, dropout 0.3 or 0.5; the same grid for every model) and the
# indeterminate threshold. Test patients are never used for any choice. Each model is trained with 5 seeds and
# the averaged probabilities are scored; the spread across seeds is shown too.
#
# Needs PyTorch and a GPU (Colab: Runtime -> Change runtime type -> GPU); about 80 minutes on a laptop GPU.
# Without a GPU the section is skipped.

# %%
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F_
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

DEEP_RUN = torch.cuda.is_available()
DEVICE = "cuda" if DEEP_RUN else "cpu"
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
PRE_S, POST_S = 30, 135                  # window: onset - 30 s ... onset + 135 s
WIN_S = PRE_S + POST_S
N_PHASES = 6                             # baseline, event thirds 1-3, recovery, after recovery
DEEP_SEEDS = [0, 1, 2, 3, 4]
DEEP_GRID = list(itertools.product([1e-3, 3e-4], [0.3, 0.5]))      # learning rate x dropout


def event_window(ppg25: np.ndarray, spo2: np.ndarray, onset: int) -> np.ndarray:
    """3 x (WIN_S * 25) array: normalised PPG, SpO2 relative to its baseline, PPG-valid mask."""
    n_s = len(spo2)
    T = WIN_S * FS_DL
    a = onset - PRE_S
    ppg = np.full(T, np.nan, np.float32)
    sp = np.full(WIN_S, np.nan, np.float32)
    lo, hi = max(a, 0), min(a + WIN_S, n_s)
    ppg[(lo - a) * FS_DL:(hi - a) * FS_DL] = ppg25[lo * FS_DL:hi * FS_DL]
    sp[lo - a:hi - a] = spo2[lo:hi]
    valid = np.isfinite(ppg)
    if valid.sum() > 10:
        med = np.median(ppg[valid])
        iqr = np.subtract(*np.percentile(ppg[valid], [75, 25]))
        ppg = np.clip((ppg - med) / (iqr + 1e-6), -10, 10)
    ppg = np.where(valid, ppg, 0.0)
    base = np.nanmedian(sp[:PRE_S]) if np.isfinite(sp[:PRE_S]).any() else (np.nanmedian(sp) if np.isfinite(sp).any() else 95.0)
    sp = (sp - base) / 5.0
    ok = np.isfinite(sp)
    sp = np.interp(np.arange(WIN_S), np.flatnonzero(ok), sp[ok]) if ok.any() else np.zeros(WIN_S)
    sp25 = np.interp(np.arange(T) / FS_DL, np.arange(WIN_S) + 0.5, sp)
    return np.stack([ppg, sp25, valid]).astype(np.float32)


def phase_labels(duration_s: np.ndarray) -> np.ndarray:
    """Phase of each second of the window (N x WIN_S): 0 baseline, 1-3 event thirds, 4 recovery, 5 after."""
    d = np.asarray(duration_s, float)[:, None]
    t = np.broadcast_to(np.arange(WIN_S)[None, :] - PRE_S, (len(d), WIN_S))
    ph = np.full((len(d), WIN_S), 5, np.int64)
    ph[t < 0] = 0
    inside = (t >= 0) & (t < d)
    third = np.minimum((3 * t / np.maximum(d, 1)).astype(int), 2)
    ph[inside] = 1 + third[inside]
    ph[(t >= d) & (t < d + RECOVERY_S)] = 4
    return ph


Xw = np.stack([event_window(night[r.patient_id]["ppg25"], night[r.patient_id]["spo2"], int(r.onset_s))
               for r in apn.itertuples()])
Pw = phase_labels((apn.offset_s - apn.onset_s).to_numpy())
yw = pd.Series(ya).map({c: i for i, c in enumerate(CLASSES)}).to_numpy(np.int64)
foldw = apn.fold.to_numpy()
print(Xw.shape, "windows (event x channel x samples);", f"PPG valid {Xw[:, 2].mean():.1%};",
      "GPU:", torch.cuda.get_device_name(0) if DEEP_RUN else "none, section skipped")

# %%
class Front(nn.Module):
    """Shared convolutional front end: 25 Hz in, one feature vector per second out."""

    def __init__(self, c_in=3, width=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(5),
            nn.Conv1d(32, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(), nn.MaxPool1d(5),
            nn.Conv1d(width, width, 3, padding=1), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x):                # (B, C, WIN_S*25) -> (B, width, WIN_S)
        return self.net(x)


class M3CNN(nn.Module):
    """M3: 1D CNN, raw signal classification."""

    def __init__(self, n_cls=3, width=64, dropout=0.3):
        super().__init__()
        self.front = Front(width=width, dropout=dropout)
        self.body = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=8, dilation=4), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(2 * width, n_cls)

    def forward(self, x, phase=None):
        h = self.body(self.front(x))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


class M4CNNBiLSTM(nn.Module):
    """M4: CNN-BiLSTM, temporal pattern learning (mean + max over time)."""

    def __init__(self, n_cls=3, width=64, hidden=64, dropout=0.3):
        super().__init__()
        self.front = Front(width=width, dropout=dropout)
        self.lstm = nn.LSTM(width, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * hidden, n_cls)

    def forward(self, x, phase=None):
        h, _ = self.lstm(self.front(x).transpose(1, 2))
        h = self.drop(h)
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1))


class Attention(nn.Module):
    def __init__(self, d, d_att=64):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d_att), nn.Tanh(), nn.Linear(d_att, 1))

    def forward(self, h, mask=None):     # h (B, T, d); mask (B, T) bool, True = attend
        s = self.score(h).squeeze(-1)
        if mask is not None:
            s = s.masked_fill(~mask, -1e9)
        w = torch.softmax(s, 1)
        if mask is not None:
            w = w * mask.any(1, keepdim=True)          # a phase absent from the window pools to zero
        return (w.unsqueeze(-1) * h).sum(1), w


class M5Attention(nn.Module):
    """M5: CNN-BiLSTM + attention. No phase information."""

    def __init__(self, n_cls=3, width=64, hidden=64, dropout=0.3):
        super().__init__()
        self.front = Front(width=width, dropout=dropout)
        self.lstm = nn.LSTM(width, hidden, batch_first=True, bidirectional=True)
        self.att = Attention(2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_cls)

    def forward(self, x, phase=None):
        h, _ = self.lstm(self.front(x).transpose(1, 2))
        z, _ = self.att(self.drop(h))
        return self.head(z)


class M6PhaseAware(nn.Module):
    """M6: phase-aware CNN-BiLSTM + attention. Same front end, LSTM and attention as M5, plus explicit phase:
    the phase of each second is appended to the LSTM input, and attention pools each phase separately
    (baseline, event thirds, recovery) so the classifier can compare how the signals change between phases."""

    def __init__(self, n_cls=3, width=64, hidden=64, dropout=0.3):
        super().__init__()
        self.front = Front(width=width, dropout=dropout)
        self.lstm = nn.LSTM(width + N_PHASES, hidden, batch_first=True, bidirectional=True)
        self.att = Attention(2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.pooled = N_PHASES - 1                      # "after recovery" is not pooled on its own
        self.head = nn.Linear(2 * hidden * self.pooled, n_cls)

    def forward(self, x, phase):
        f = self.front(x).transpose(1, 2)
        oh = F_.one_hot(phase, N_PHASES).float()
        h, _ = self.lstm(torch.cat([f, oh], -1))
        h = self.drop(h)
        z = [self.att(h, phase == k)[0] for k in range(self.pooled)]
        return self.head(torch.cat(z, 1))


class M5EventMask(nn.Module):
    """Control for M6: M5 plus one channel saying whether each second is inside the event. It knows where the
    event starts and ends (and so its length) but gets no thirds and no per-phase pooling."""

    def __init__(self, n_cls=3, width=64, hidden=64, dropout=0.3):
        super().__init__()
        self.front = Front(width=width, dropout=dropout)
        self.lstm = nn.LSTM(width + 1, hidden, batch_first=True, bidirectional=True)
        self.att = Attention(2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_cls)

    def forward(self, x, phase):
        inside = ((phase >= 1) & (phase <= 3)).float().unsqueeze(-1)
        h, _ = self.lstm(torch.cat([self.front(x).transpose(1, 2), inside], -1))
        z, _ = self.att(self.drop(h))
        return self.head(z)


MODELS = {"M3 1D CNN": M3CNN, "M4 CNN-BiLSTM": M4CNNBiLSTM,
          "M5 CNN-BiLSTM + attention": M5Attention, "M6 phase-aware CNN-BiLSTM + attention": M6PhaseAware}
CONTROLS = {"M5 + event mask (control)": M5EventMask}
DEEP_MODELS = {**MODELS, **CONTROLS}


TRAIN = dict(lr=1e-3, weight_decay=1e-2, batch=32, max_epochs=100, patience=10, noise=0.05, scale=(0.8, 1.2))


def augment(xb, gen):
    """Mild noise and amplitude scaling on the PPG channel (plan, section 7)."""
    b = xb.shape[0]
    s = torch.empty(b, 1, device=xb.device).uniform_(*TRAIN["scale"], generator=gen)
    xb = xb.clone()
    xb[:, 0] = xb[:, 0] * s + TRAIN["noise"] * torch.randn(xb[:, 0].shape, device=xb.device, generator=gen)
    xb[:, 1] = xb[:, 1] + 0.01 * torch.randn(xb[:, 1].shape, device=xb.device, generator=gen)
    return xb


@torch.no_grad()
def predict(model, X, P, device, batch=256):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        pb = torch.from_numpy(P[i:i + batch]).to(device)
        out.append(torch.softmax(model(xb, pb), 1).cpu().numpy())
    return np.concatenate(out)


def macro_f1(y, p):
    return f1_score(y, p.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)


def class_loss(logits, y, w, kind="ce", gamma=2.0):
    """Class-weighted cross-entropy, or class-weighted focal loss (plan, section 7)."""
    if kind == "ce":
        return F_.cross_entropy(logits, y, weight=w)
    ce = F_.cross_entropy(logits, y, reduction="none")
    pt = torch.exp(-ce)
    return (w[y] * (1 - pt) ** gamma * ce).sum() / w[y].sum()


def train_one(model_cls, Xtr, Ptr, ytr, Xva, Pva, yva, seed, device, log=None, lr=None, dropout=0.3,
              batch=None, loss="ce", on_epoch=None):
    """Weighted cross-entropy (or focal loss), AdamW, early stopping on validation macro-F1 (patience 10, max 100
    epochs). on_epoch(epoch, validation macro-F1) is called after every epoch (used by Optuna to prune)."""
    batch = batch or TRAIN["batch"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    model = model_cls(dropout=dropout).to(device)
    counts = np.bincount(ytr, minlength=3)
    w = torch.tensor(len(ytr) / (3 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr or TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    Xt, Pt, yt = (torch.from_numpy(a).to(device) for a in (Xtr, Ptr, ytr))
    rng = np.random.default_rng(seed)
    best, best_state, wait, epochs = -1.0, None, 0, 0
    for ep in range(TRAIN["max_epochs"]):
        model.train()
        order = torch.from_numpy(rng.permutation(len(ytr))).to(device)
        for i in range(0, len(order), batch):
            j = order[i:i + batch]
            if len(j) < 2:
                continue
            l_ = class_loss(model(augment(Xt[j], gen), Pt[j]), yt[j], w, loss)
            opt.zero_grad()
            l_.backward()
            opt.step()
        score = macro_f1(yva, predict(model, Xva, Pva, device))
        epochs = ep + 1
        if on_epoch is not None:
            on_epoch(ep, score)
        if score > best + 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= TRAIN["patience"]:
                break
    model.load_state_dict(best_state)
    if log is not None:
        log.append({"epochs": epochs, "val_macro_F1": best})
    return model


def run_cv(model_cls, X, P, y, pid, fold, seeds, device, lr=1e-3, dropout=0.3, split_seed=42, verbose=None):
    """Same 5 patient folds; inside each training fold 1/5 of the patients are validation (early stopping,
    indeterminate threshold, settings). Returns test probabilities per seed, validation (indices, probabilities)
    per seed and fold, and the training log."""
    test = {s: np.zeros((len(y), 3), np.float32) for s in seeds}
    val = {s: {} for s in seeds}
    log = []
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        itr, iva = next(StratifiedGroupKFold(5, shuffle=True, random_state=split_seed).split(tr, y[tr], pid[tr]))
        itr, iva = tr[itr], tr[iva]
        for s in seeds:
            m = train_one(model_cls, X[itr], P[itr], y[itr], X[iva], P[iva], y[iva], seed=1000 * s + k,
                          device=device, log=log, lr=lr, dropout=dropout)
            test[s][te] = predict(m, X[te], P[te], device)
            val[s][k] = (iva, predict(m, X[iva], P[iva], device))
            log[-1].update(fold=k, seed=s)
            if verbose:
                verbose(log[-1])
    return test, val, log

# %%
deep_runs = {}
if DEEP_RUN:
    for name, cls in DEEP_MODELS.items():
        tune = []
        for lr, dr in DEEP_GRID:                         # settings chosen on validation patients only
            _, _, log = run_cv(cls, Xw, Pw, yw, ga, foldw, [0], DEVICE, lr=lr, dropout=dr, split_seed=SEED)
            tune.append((np.mean([q["val_macro_F1"] for q in log]), lr, dr))
        _, lr, dr = max(tune)
        test, val, log = run_cv(cls, Xw, Pw, yw, ga, foldw, DEEP_SEEDS, DEVICE, lr=lr, dropout=dr, split_seed=SEED)
        deep_runs[name] = {"test": test, "val": val, "lr": lr, "dropout": dr,
                           "epochs": np.median([q["epochs"] for q in log])}
        print(f"{name}: learning rate {lr}, dropout {dr}, median {deep_runs[name]['epochs']:.0f} epochs", flush=True)

# %%
def deep_scores(pred, withheld=None) -> dict:
    p, r, f, _ = precision_recall_fscore_support(ya, pred, labels=CLASSES, zero_division=0)
    out = {"accuracy": (pred == ya).mean(), "balanced accuracy": balanced_accuracy_score(ya, pred),
           "macro-F1": f.mean(), "recall OA": r[0], "recall CA": r[1], "recall MA": r[2], "precision MA": p[2],
           "false MA predictions": int(((pred == "MA") & (ya != "MA")).sum())}
    if withheld is not None:
        typed = withheld != "INDETERMINATE"
        out["coverage (with indeterminate)"] = typed.mean()
        out["macro-F1 on typed"] = f1_score(ya[typed], withheld[typed], labels=CLASSES, average="macro")
    return out


if DEEP_RUN:
    C = np.array(CLASSES)
    deep_pred = {"M2 gradient boosting (features)": signal_pred["E3 PPG + SpO2"]}
    for name, run in deep_runs.items():
        p = np.mean([run["test"][s] for s in DEEP_SEEDS], 0)         # average of the 5 seeds
        withheld = np.empty(len(apn), object)
        for k in range(5):
            iva = run["val"][DEEP_SEEDS[0]][k][0]
            pv = np.mean([run["val"][s][k][1] for s in DEEP_SEEDS], 0)
            tau = choose_tau(pv, ya[iva], CLASSES)                 # threshold from validation patients
            te = foldw == k
            withheld[te] = np.where(p[te].max(1) >= tau, C[p[te].argmax(1)], "INDETERMINATE")
        deep_pred[name] = (C[p.argmax(1)], withheld)
    rows = []
    for name, (pred, withheld) in deep_pred.items():
        r = {"model": name, **deep_scores(pred, withheld)}
        if name in deep_runs:
            seeds = [deep_scores(C[deep_runs[name]["test"][s].argmax(1)]) for s in DEEP_SEEDS]
            r["recall MA, 5 seeds"] = f"{min(q['recall MA'] for q in seeds):.2f}-{max(q['recall MA'] for q in seeds):.2f}"
            r["false MA, 5 seeds"] = f"{min(q['false MA predictions'] for q in seeds)}-{max(q['false MA predictions'] for q in seeds)}"
            r["learning rate"], r["dropout"] = deep_runs[name]["lr"], deep_runs[name]["dropout"]
        rows.append(r)
    deep_table = pd.DataFrame(rows).set_index("model")
    deep_table = deep_table.round({c: 3 for c in deep_table.columns if c != "learning rate"})
    deep_table.to_csv(OUT / "deep_models_expert_events.csv")
    display(deep_table)

    # M6 against M5 (the plan's comparison) and against the event-mask control; patients resampled 1,000 times
    M5_, M5E_, M6_ = "M5 CNN-BiLSTM + attention", "M5 + event mask (control)", "M6 phase-aware CNN-BiLSTM + attention"
    rng = np.random.default_rng(SEED)
    pat_rows = {p: np.flatnonzero(ga == p) for p in np.unique(ga)}
    boot = {"M6 - M5": [], "M6 - M5 + event mask": []}
    for _ in range(1000):
        idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
        if not (ya[idx] == "MA").any():
            continue
        val = {}
        for name in (M5_, M5E_, M6_):
            pr = deep_pred[name][0][idx]
            val[name] = np.array([(pr[ya[idx] == "MA"] == "MA").mean(), ((pr == "MA") & (ya[idx] != "MA")).sum(),
                                  f1_score(ya[idx], pr, labels=CLASSES, average="macro")])
        boot["M6 - M5"].append(val[M6_] - val[M5_])
        boot["M6 - M5 + event mask"].append(val[M6_] - val[M5E_])
    deep_diff = pd.DataFrame({k: {m: f"{np.mean(v, 0)[i]:+.3f} [{np.percentile(v, 2.5, 0)[i]:+.3f}, "
                                     f"{np.percentile(v, 97.5, 0)[i]:+.3f}]"
                                  for i, m in enumerate(("recall MA", "false MA predictions", "macro-F1"))}
                              for k, v in ((k, np.array(v)) for k, v in boot.items())}).T
    deep_diff.to_csv(OUT / "deep_models_bootstrap.csv")
    display(deep_diff)
else:
    print("No GPU: section 8.7 skipped.")

# %% [markdown]
# ### 8.8 M7: gradient boosting + phase-aware deep model (OSASUD Classification Plan, sections 6 and 7)
# The plan's M7 combines the feature model (M2; gradient boosting here instead of XGBoost) with the proposed deep
# model (M6) by averaging their probabilities; the plan asks for *calibrated* probabilities.
#
# * **Probabilities:** M6's are the average of its 5 seeds (section 8.7). For M2, the validation patients of each
#   training fold (the same patients the deep models used) are scored by a model fit on the other training
#   patients, and the test patients by the model fit on all training patients (the same M2 as in section 8.5).
# * **Calibration** was tried on the validation patients and checked on the test patients (first table below),
#   with the log loss weighting each class equally, as in training (a uniform guess scores ln 3 = 1.099).
#   Temperature scaling chooses the largest temperature allowed, which flattens the probabilities to almost
#   uniform (all three models are so overconfident that a flat guess has a lower log loss on new patients).
#   Class-balanced Platt scaling (multinomial logistic regression on the log-probabilities) helps M2 but makes
#   the deep models worse on the test patients, and the Platt-calibrated average types worse (shown as well).
#   So **M7 averages the uncalibrated probabilities**; both models were trained with balanced class weights, so
#   their probabilities are on the same balanced scale.
# * **Weights:** equal (0.5 / 0.5), fixed. A weight chosen on the validation patients is biased toward the deep
#   model, because its epoch and settings were chosen on those same patients and its validation probabilities
#   look better than they are; that version is shown as well.
# * **Indeterminate threshold** from the validation patients, as everywhere else.
# * For comparison: M2 + M5 (attention model without phase information), combined the same way.
# * Equal weights and uncalibrated probabilities were chosen after a development run on these same patients,
#   so the M7 result is slightly optimistic.

# %%
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def balanced_log_loss(yt, p):
    n = {c: (yt == c).sum() for c in CLASSES}
    return log_loss(yt, p, labels=CLASSES, sample_weight=np.array([len(yt) / (3 * n[c]) for c in yt]))


def temperature(p, T):
    z = np.log(np.clip(p, 1e-9, 1)) / T
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def calibrator(kind, pv, yv):
    """Fitted on validation patients; returns a function that calibrates probabilities."""
    if kind == "temperature":
        T = float(np.exp(minimize_scalar(lambda t: balanced_log_loss(yv, temperature(pv, np.exp(t))),
                                         bounds=(np.log(0.05), np.log(100)), method="bounded").x))
        return lambda p: temperature(p, T)
    m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(np.log(np.clip(pv, 1e-4, 1)), yv)
    order = [list(m.classes_).index(c) for c in CLASSES]
    return lambda p: m.predict_proba(np.log(np.clip(p, 1e-4, 1)))[:, order]


if DEEP_RUN:
    M2_ = "M2 gradient boosting (features)"
    VAL_IDX = {k: deep_runs[M6_]["val"][DEEP_SEEDS[0]][k][0] for k in range(5)}
    Xe = Xa[TYP_FEATURES]
    m2_test, m2_val = np.zeros((len(apn), 3)), {}
    for k in range(5):
        tr, te = np.flatnonzero(foldw != k), foldw == k
        inner = np.setdiff1d(tr, VAL_IDX[k])
        m2_val[k] = proba(typ_model().fit(Xe.iloc[inner], ya[inner]), Xe.iloc[VAL_IDX[k]], CLASSES)
        m2_test[te] = proba(typ_model().fit(Xe.iloc[tr], ya[tr]), Xe[te], CLASSES)
    print("M2 answers identical to section 8.5:", bool((C[m2_test.argmax(1)] == deep_pred[M2_][0]).all()))
    probs = {M2_: (m2_test, m2_val)}
    for name in (M5_, M6_):
        run = deep_runs[name]
        probs[name] = (np.mean([run["test"][s] for s in DEEP_SEEDS], 0),
                       {k: np.mean([run["val"][s][k][1] for s in DEEP_SEEDS], 0) for k in range(5)})
    np.savez_compressed(OUT / "m7_probabilities.npz", y=ya, fold=foldw, **{f"val_idx_k{k}": v for k, v in VAL_IDX.items()},
                        **{f"{n.split()[0]}_{part}": arr for n, (t, v) in probs.items()
                           for part, arr in [("test", t)] + [(f"val_k{k}", v[k]) for k in range(5)]})

    def calibrated(name, kind):
        out = np.zeros_like(probs[name][0])
        for k in range(5):
            te = foldw == k
            out[te] = calibrator(kind, probs[name][1][k], ya[VAL_IDX[k]])(probs[name][0][te])
        return out

    cal = {(name, kind): calibrated(name, kind) for name in (M2_, M5_, M6_) for kind in ("temperature", "Platt")}
    cal_table = pd.DataFrame({name: {"uncalibrated": balanced_log_loss(ya, probs[name][0]),
                                     **{kind: balanced_log_loss(ya, cal[name, kind]) for kind in ("temperature", "Platt")}}
                              for name in (M2_, M5_, M6_)}).T.round(3)
    cal_table.to_csv(OUT / "m7_calibration.csv")
    print("Class-balanced log loss on test patients (uniform guess: 1.099):")
    display(cal_table)

    W_GRID = np.round(np.arange(0, 1.01, 0.1), 1)

    def ensemble(a, b, weight=0.5, kind=None):
        """Average of the probabilities of models a and b; weight = weight of a, or "validation"."""
        (pa, pav), (pb, pbv) = probs[a], probs[b]
        out, withheld, ws = np.zeros_like(pa), np.empty(len(apn), object), []
        for k in range(5):
            yv, te = ya[VAL_IDX[k]], foldw == k
            fa = calibrator(kind, pav[k], yv) if kind else (lambda p: p)
            fb = calibrator(kind, pbv[k], yv) if kind else (lambda p: p)
            va, vb = fa(pav[k]), fb(pbv[k])
            w = weight
            if weight == "validation":
                w = max(W_GRID, key=lambda w: f1_score(yv, C[(w * va + (1 - w) * vb).argmax(1)], labels=CLASSES,
                                                       average="macro"))
            out[te] = w * fa(pa[te]) + (1 - w) * fb(pb[te])
            tau = choose_tau(w * va + (1 - w) * vb, yv, CLASSES)
            withheld[te] = np.where(out[te].max(1) >= tau, C[out[te].argmax(1)], "INDETERMINATE")
            ws.append(w)
        return out, withheld, ws

    M7_ = "M7 = M2 + M6 (equal weights)"
    variants = {M7_: (M2_, M6_, 0.5, None),
                "M2 + M6, weight chosen on validation": (M2_, M6_, "validation", None),
                "M2 + M6, Platt-calibrated": (M2_, M6_, 0.5, "Platt"),
                "M2 + M5 (equal weights)": (M2_, M5_, 0.5, None)}
    rows, m7_pred, m7_withheld = [], {}, {}
    for name in (M2_, M6_):
        m7_pred[name] = deep_pred[name][0]
        rows.append({"model": name, **deep_scores(*deep_pred[name]), "balanced log loss": balanced_log_loss(ya, probs[name][0])})
    for name, (a, b, w, kind) in variants.items():
        p, withheld, ws = ensemble(a, b, w, kind)
        m7_pred[name], m7_withheld[name] = C[p.argmax(1)], withheld
        rows.append({"model": name, **deep_scores(m7_pred[name], withheld), "balanced log loss": balanced_log_loss(ya, p),
                     "M2 weight per fold": "/".join(f"{q:.1f}" for q in ws)})
    m7_table = pd.DataFrame(rows).set_index("model").round(3)
    m7_table.to_csv(OUT / "m7_ensemble.csv")
    display(m7_table)

    rng = np.random.default_rng(SEED)
    pat_rows = {p: np.flatnonzero(ga == p) for p in np.unique(ga)}
    pairs = {"M7 - M2": (M7_, M2_), "M7 - M6": (M7_, M6_), "M2 + M5 - M2": ("M2 + M5 (equal weights)", M2_)}
    boot = {k: [] for k in pairs}
    for _ in range(1000):
        idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
        if not (ya[idx] == "MA").any():
            continue
        val = {}
        for name in sorted({n for pair in pairs.values() for n in pair}):
            pr, yy = m7_pred[name][idx], ya[idx]
            val[name] = np.array([balanced_accuracy_score(yy, pr), f1_score(yy, pr, labels=CLASSES, average="macro"),
                                  (pr[yy == "MA"] == "MA").mean(), ((pr == "MA") & (yy != "MA")).sum()])
        for k, (a, b) in pairs.items():
            boot[k].append(val[a] - val[b])
    m7_diff = pd.DataFrame({k: {m: f"{np.mean(v, 0)[i]:+.3f} [{np.percentile(v, 2.5, 0)[i]:+.3f}, "
                                   f"{np.percentile(v, 97.5, 0)[i]:+.3f}]"
                                for i, m in enumerate(("balanced accuracy", "macro-F1", "recall MA", "false MA predictions"))}
                            for k, v in ((k, np.array(v)) for k, v in boot.items())}).T
    m7_diff.to_csv(OUT / "m7_bootstrap.csv")
    display(m7_diff)
else:
    print("No GPU: section 8.8 skipped.")

# %% [markdown]
# ### 8.9 Optuna tuning (OSASUD Classification Plan, section 7)
# The plan asks for hyperparameters tuned with Optuna on validation patients, with test patients kept apart.
#
# * **One Optuna study per outer fold**, using only that fold's validation patients (the same patients as in
#   sections 8.7 and 8.8; one fifth of the training patients). The settings of section 8.7 were chosen on the
#   validation F1 *averaged over all 5 folds*, and the validation patients of the other folds include this
#   fold's test patients, so the test patients had a small influence on those settings. Tuning each fold on its
#   own validation patients avoids that.
# * **M2** (gradient boosting): learning rate 0.01-0.3, 100-600 trees, 7-63 leaves, 5-80 events per leaf,
#   L2 penalty 0.001-10; 50 trials per fold. The indeterminate threshold is chosen as in section 8.5.
# * **M5, M6 and the M5 + event mask control** get the same budget: 20 trials per fold, each one training run
#   (seed of the first run in section 8.7). Search space from the plan: learning rate 1e-4-1e-3, dropout 0.2-0.5,
#   batch size 16 / 32 / 64, class-weighted cross-entropy or focal loss. Trials that are below the median of
#   earlier trials after 10 epochs are stopped early. The best settings are then trained with the 5 seeds, and
#   the threshold for indeterminate comes from the validation patients, as in section 8.7.
# * The first trial of every study is the setting used so far, so tuning can only match or beat it on the
#   validation patients.
# * **Tuned M7:** tuned M2 + tuned M6, combined as in section 8.8.
#
# Takes about 1.5 hours on a laptop GPU (the deep models); skipped without a GPU.

# %%
try:
    import optuna
except ImportError:                                   # not preinstalled in Colab
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "optuna"])
    import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
OPTUNA_TRIALS_M2, OPTUNA_TRIALS_DEEP = 50, 20
OPTUNA_DEEP = [M5_, M6_, M5E_] if DEEP_RUN else []
M2_DEFAULT = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)


def m2_model(**hp):
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED, **hp)


def m2_space(trial):
    return dict(learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                max_iter=trial.suggest_int("max_iter", 100, 600, step=50),
                max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 7, 63),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 80),
                l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10, log=True))


def deep_space(trial):
    return dict(lr=trial.suggest_float("lr", 1e-4, 1e-3, log=True),
                dropout=trial.suggest_float("dropout", 0.2, 0.5),
                batch=trial.suggest_categorical("batch", [16, 32, 64]),
                loss=trial.suggest_categorical("loss", ["ce", "focal"]))


def new_study(pruner=None):
    return optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED), pruner=pruner)


tuned, tuned_params = {}, []
if DEEP_RUN:
    # M2
    p_test, p_val, withheld = np.zeros((len(apn), 3)), {}, np.empty(len(apn), object)
    for k in range(5):
        tr, te = np.flatnonzero(foldw != k), foldw == k
        iva = VAL_IDX[k]
        itr = np.setdiff1d(tr, iva)

        def objective(trial):
            m = m2_model(**m2_space(trial)).fit(Xe.iloc[itr], ya[itr])
            return f1_score(ya[iva], m.predict(Xe.iloc[iva]), labels=CLASSES, average="macro")

        study = new_study()
        study.enqueue_trial(M2_DEFAULT)
        study.optimize(objective, n_trials=OPTUNA_TRIALS_M2)
        hp = study.best_params
        tuned_params.append({"model": M2_, "fold": k, "validation macro-F1": study.best_value,
                             "default validation macro-F1": study.trials[0].value, **hp})
        p_val[k] = proba(m2_model(**hp).fit(Xe.iloc[itr], ya[itr]), Xe.iloc[iva], CLASSES)
        model, tau = fit_stage2(Xe.iloc[tr].reset_index(drop=True), ya[tr], ga[tr], CLASSES, lambda: m2_model(**hp))
        p_test[te] = proba(model, Xe[te], CLASSES)
        withheld[te] = np.where(p_test[te].max(1) >= tau, C[p_test[te].argmax(1)], "INDETERMINATE")
    tuned[M2_] = {"test": p_test, "val": p_val, "withheld": withheld}
    print(f"{M2_} tuned", flush=True)

    # M5, M6 and the control: same budget
    for name in OPTUNA_DEEP:
        cls = DEEP_MODELS[name]
        test = {s: np.zeros((len(apn), 3), np.float32) for s in DEEP_SEEDS}
        val = {s: {} for s in DEEP_SEEDS}
        for k in range(5):
            tr, te = np.flatnonzero(foldw != k), np.flatnonzero(foldw == k)
            iva = VAL_IDX[k]
            itr = np.setdiff1d(tr, iva)

            def objective(trial):
                hp = deep_space(trial)

                def report(ep, score):
                    trial.report(score, ep)
                    if trial.should_prune():
                        raise optuna.TrialPruned()

                log = []
                train_one(cls, Xw[itr], Pw[itr], yw[itr], Xw[iva], Pw[iva], yw[iva], seed=k, device=DEVICE,
                          log=log, on_epoch=report, **hp)
                return log[-1]["val_macro_F1"]

            study = new_study(optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10))
            study.enqueue_trial({"lr": deep_runs[name]["lr"], "dropout": deep_runs[name]["dropout"], "batch": 32,
                                 "loss": "ce"})
            study.optimize(objective, n_trials=OPTUNA_TRIALS_DEEP)
            hp = study.best_params
            tuned_params.append({"model": name, "fold": k, "validation macro-F1": study.best_value,
                                 "default validation macro-F1": study.trials[0].value,
                                 "pruned trials": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
                                 **hp})
            for s in DEEP_SEEDS:
                m = train_one(cls, Xw[itr], Pw[itr], yw[itr], Xw[iva], Pw[iva], yw[iva], seed=1000 * s + k,
                              device=DEVICE, **hp)
                test[s][te] = predict(m, Xw[te], Pw[te], DEVICE)
                val[s][k] = predict(m, Xw[iva], Pw[iva], DEVICE)
            del m
            torch.cuda.empty_cache()
            print(f"{name}, fold {k}: {hp}, validation macro-F1 {study.best_value:.3f}", flush=True)
        p = np.mean([test[s] for s in DEEP_SEEDS], 0)
        pv = {k: np.mean([val[s][k] for s in DEEP_SEEDS], 0) for k in range(5)}
        withheld = np.empty(len(apn), object)
        for k in range(5):
            te = foldw == k
            tau = choose_tau(pv[k], ya[VAL_IDX[k]], CLASSES)
            withheld[te] = np.where(p[te].max(1) >= tau, C[p[te].argmax(1)], "INDETERMINATE")
        tuned[name] = {"test": p, "val": pv, "withheld": withheld, "seeds": test}

    # tuned M7 = tuned M2 + tuned M6, as in section 8.8
    for name in (M2_, M6_):
        probs[name + ", tuned"] = (tuned[name]["test"], tuned[name]["val"])
    p, withheld, _ = ensemble(M2_ + ", tuned", M6_ + ", tuned", 0.5)
    tuned[M7_] = {"test": p, "withheld": withheld}

    rows, opt_pred = [], {}
    for name in (M2_, M5_, M6_, M5E_, M7_):
        before = (m7_pred[M7_], m7_withheld[M7_]) if name == M7_ else deep_pred[name]
        opt_pred[name, "before"] = before[0]
        rows.append({"model": name, "settings": "before tuning", **deep_scores(*before)})
        opt_pred[name, "Optuna"] = C[tuned[name]["test"].argmax(1)]
        r = {"model": name, "settings": "Optuna", **deep_scores(opt_pred[name, "Optuna"], tuned[name]["withheld"])}
        if "seeds" in tuned[name]:
            seeds = [deep_scores(C[tuned[name]["seeds"][s].argmax(1)]) for s in DEEP_SEEDS]
            r["recall MA, 5 seeds"] = f"{min(q['recall MA'] for q in seeds):.2f}-{max(q['recall MA'] for q in seeds):.2f}"
        rows.append(r)
    optuna_table = pd.DataFrame(rows).set_index(["model", "settings"]).round(3)
    optuna_table.to_csv(OUT / "optuna_expert_events.csv")
    display(optuna_table)
    optuna_params = pd.DataFrame(tuned_params).round(4)
    optuna_params.to_csv(OUT / "optuna_params.csv", index=False)
    display(optuna_params)

    rng = np.random.default_rng(SEED)
    pat_rows = {p: np.flatnonzero(ga == p) for p in np.unique(ga)}
    pairs = {"M6 - M5 (both tuned)": ((M6_, "Optuna"), (M5_, "Optuna")),
             "M6 - M5 + event mask (both tuned)": ((M6_, "Optuna"), (M5E_, "Optuna")),
             "M2 tuned - M2": ((M2_, "Optuna"), (M2_, "before")),
             "M7 tuned - M2 tuned": ((M7_, "Optuna"), (M2_, "Optuna"))}
    boot = {k: [] for k in pairs}
    for _ in range(1000):
        idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
        if not (ya[idx] == "MA").any():
            continue
        val = {}
        for key in sorted({n for pair in pairs.values() for n in pair}):
            pr, yy = opt_pred[key][idx], ya[idx]
            val[key] = np.array([balanced_accuracy_score(yy, pr), f1_score(yy, pr, labels=CLASSES, average="macro"),
                                 (pr[yy == "MA"] == "MA").mean(), ((pr == "MA") & (yy != "MA")).sum()])
        for k, (a, b) in pairs.items():
            boot[k].append(val[a] - val[b])
    optuna_diff = pd.DataFrame({k: {m: f"{np.mean(v, 0)[i]:+.3f} [{np.percentile(v, 2.5, 0)[i]:+.3f}, "
                                       f"{np.percentile(v, 97.5, 0)[i]:+.3f}]"
                                    for i, m in enumerate(("balanced accuracy", "macro-F1", "recall MA",
                                                           "false MA predictions"))}
                                for k, v in ((k, np.array(v)) for k, v in boot.items())}).T
    optuna_diff.to_csv(OUT / "optuna_bootstrap.csv")
    display(optuna_diff)
else:
    print("No GPU: section 8.9 skipped.")

# %% [markdown]
# ## 9. Aggregate events across the night (samsung.pdf)
# Per patient: events per hour from the two-stage output against the expert. Expert indices use hours of
# recording (as in the dataset paper); estimated ones use hours with PPG or SpO2. ODI3 (SpO2 drops of >= 3 %
# from the previous 2-min maximum, per hour of SpO2) is a simple oximetry-only comparison for AHI.
#
# * **AHI** (Stage 1): all detections per hour.
# * **OAI / CAI / MAI**: detections typed OA / CA / MA per hour (variants A, B and C), against expert
#   obstructive / central / mixed apneas per hour. A central apnea index >= 5 / h is used as the cutoff for
#   relevant central apnea (assumption; OSASUD has no central hypopnea labels, so cAHI as in Massie et al.
#   cannot be computed).

# %%
def odi3(sp):
    drop = sp <= roll(sp, 120, "max") - 3
    return len(seg_runs(drop, 3)) / max(np.isfinite(sp).sum() / 3600, 1e-9)


def night_table(dets_, F_) -> pd.DataFrame:
    """Events per hour for every patient: expert, Stage 1 (AHI), ODI3, and OA / CA / MA per variant."""
    rows = []
    for p in PIDS:
        S = night[p]
        rec_h, valid_h = S["n"] / 3600, max(F_.valid[F_.patient_id == p].sum() / 3600, 1e-9)
        d = dets_[dets_.patient_id == p]
        row = {"patient_id": p, "fold": fold_of[p],
               "AHI_expert": len(true_events[p]) / rec_h, "AHI_est": len(d) / valid_h, "ODI3": odi3(S["spo2"])}
        for c in CLASSES:
            row[f"{c}I_expert"] = sum(t == c for *_, t in true_events[p]) / rec_h
            for var in "ABC":
                row[f"{c}I_{var}"] = (d[f"decision_{var}"] == c).sum() / valid_h
        for var in "ABC":
            row[f"indeterminate_per_h_{var}"] = (d[f"decision_{var}"] == "INDETERMINATE").sum() / valid_h
        rows.append(row)
    return pd.DataFrame(rows).round(1)


nightly = night_table(dets, F)
nightly.to_csv(OUT / "night_summary.csv", index=False)
display(nightly)


def r_of(a, b):
    return round(pearsonr(a, b)[0], 2) if a.std() > 0 and b.std() > 0 else np.nan


agree = [{"index": "AHI (Stage 1)", "pearson_r": r_of(nightly.AHI_expert, nightly.AHI_est),
          "mean_abs_error_per_h": round((nightly.AHI_est - nightly.AHI_expert).abs().mean(), 1)},
         {"index": "ODI3 vs expert AHI", "pearson_r": r_of(nightly.AHI_expert, nightly.ODI3),
          "mean_abs_error_per_h": round((nightly.ODI3 - nightly.AHI_expert).abs().mean(), 1)}]
for c, name in zip(CLASSES, ("Obstructive", "Central", "Mixed")):
    for var in "ABC":
        agree.append({"index": f"{name} apnea index, variant {var}",
                      "pearson_r": r_of(nightly[f"{c}I_expert"], nightly[f"{c}I_{var}"]),
                      "mean_abs_error_per_h": round((nightly[f"{c}I_{var}"] - nightly[f"{c}I_expert"]).abs().mean(), 1)})
display(pd.DataFrame(agree).set_index("index"))
for var in "ABC":
    print(f"Central apnea index >= 5/h, variant {var} (expert rows, estimate columns):")
    display(pd.crosstab(nightly.CAI_expert >= 5, nightly[f"CAI_{var}"] >= 5, rownames=["expert CAI >= 5"],
                        colnames=["estimated CAI >= 5"]))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for x, (ex, title) in zip(ax, [("AHI", "AHI (Stage 1)"), ("OAI", "Obstructive apnea index"),
                               ("CAI", "Central apnea index")]):
    if ex == "AHI":
        x.scatter(nightly.AHI_expert, nightly.AHI_est, label="Stage 1")
        hi = max(nightly.AHI_expert.max(), nightly.AHI_est.max())
    else:
        for var, mk in (("A", "o"), ("B", "x"), ("C", "^")):
            x.scatter(nightly[f"{ex}_expert"], nightly[f"{ex}_{var}"], marker=mk, label=f"variant {var}")
        hi = max(nightly[f"{ex}_expert"].max(), *(nightly[f"{ex}_{v}"].max() for v in "ABC"))
    x.plot([0, hi * 1.05 + 1], [0, hi * 1.05 + 1], "k--", lw=1)
    x.set_xlabel("expert (events/h)")
    x.set_ylabel("two-stage estimate (events/h)")
    x.set_title(title)
    x.legend()
plt.tight_layout()
plt.savefig(OUT / "night_indices.png", dpi=110)
plt.show()
print("Saved to", OUT)

# %% [markdown]
# ## 10. E5: the whole pipeline with PPG at 25 Hz (`implementation plan.md`)
# A watch records PPG at about 25 Hz, not 80 Hz. Here the raw finger PPG is resampled from 80 to 25 Hz with an
# anti-alias filter (`resample_poly(x, 5, 16)`, then rounded and clipped to 0-195 like the stored signal;
# section 3), and everything that uses it is run again: pulse-beat detection, the PPG quality checks, the
# breathing-modulation, pulse-rate and pulse-amplitude signals, Stage 1, Stage 2 (all three variants) and the
# night indices. SpO2, the expert labels, the patient folds and every model setting stay the same.
#
# * **Typing expert-marked apneas (E5 = E3 at 25 Hz):** the same 2,772 apneas (those usable at 80 Hz) and folds
#   as section 8.5, so the two runs are paired; PPG only (E2) is compared at both rates as well, because it
#   depends on the PPG alone. The 95 % intervals of the differences resample patients (1,000 times).
# * **Full pipeline:** Stage 1 and Stage 2 retrained at 25 Hz; detections are quality-checked at 25 Hz.
# * Pulse peaks are found on the 25 Hz samples, so beat times are only accurate to 40 ms (12.5 ms at 80 Hz);
#   pulse intervals are affected most.
# * The deep models (section 8.7) already use a 25 Hz copy of the PPG, so they are not rerun.

# %%
def pipeline_summary(prob_, dets_, ref_decision, F_) -> dict:
    """Headline numbers of sections 8.1, 8.2 and 9 for one run of the pipeline (variant C for the indices)."""
    v = F_.valid.to_numpy()
    p_all = np.concatenate([prob_[p] for p in PIDS])
    hit = []
    for p in PIDS:
        d = dets_[dets_.patient_id == p]
        tru = [(a, e) for a, e, _ in true_events[p]]
        hit.append((overlap(tru, list(zip(d.onset_s, d.offset_s))) > 0).any(1) if len(d) else np.zeros(len(tru), bool))
    hit = np.concatenate(hit)
    sens, prec = hit.mean(), (dets_.truth != "NONE").mean()
    truth, dec = dets_.truth, dets_.decision_C
    typed = truth.isin(CLASSES) & dec.isin(CLASSES)
    ref_typed = ref_decision != "INDETERMINATE"
    nt = night_table(dets_, F_)
    out = {"per-second AUROC": roc_auc_score(F_.y.to_numpy()[v], p_all[v]),
           "event sensitivity": sens, "event precision": prec, "event F1": 2 * sens * prec / (sens + prec),
           "Stage 2 alone: apneas given a type": ref_typed.mean(),
           "Stage 2 alone: macro-F1 on typed": f1_score(ya[ref_typed], ref_decision[ref_typed].astype(str),
                                                         labels=CLASSES, average="macro"),
           "C: detected apneas": int(truth.isin(CLASSES).sum()),
           "C: detected apneas typed": typed.sum() / truth.isin(CLASSES).sum(),
           "C: macro-F1 on typed": f1_score(truth[typed], dec[typed], labels=CLASSES, average="macro"),
           "C: accuracy on typed": (dec[typed] == truth[typed]).mean(),
           "C: balanced accuracy on typed": balanced_accuracy_score(truth[typed], dec[typed]),
           "C: central apneas typed central": int((typed & (truth == "CA") & (dec == "CA")).sum()),
           "AHI r": r_of(nt.AHI_expert, nt.AHI_est), "AHI mean abs. error": (nt.AHI_est - nt.AHI_expert).abs().mean()}
    for c, name in zip(CLASSES, ("obstructive", "central", "mixed")):
        out[f"C: {name} apnea index r"] = r_of(nt[f"{c}I_expert"], nt[f"{c}I_C"])
    pos, est = nt.CAI_expert >= 5, nt.CAI_C >= 5
    out["C: patients with CAI >= 5/h found"] = int((pos & est).sum())
    out["C: CAI >= 5/h false positives"] = int((~pos & est).sum())
    return {k: (round(float(x), 3) if isinstance(x, (float, np.floating)) else x) for k, x in out.items()}


# 1. Wearable signals at 25 Hz, and how they compare with 80 Hz
night80, F80, resp_med80, cache80 = night, F, NIGHT_RESP_MED, dict(_feat_cache)
night25 = {}
for pid in tqdm(PIDS, desc="E5: wearable signals at 25 Hz"):
    S = night80[pid]
    night25[pid] = process_night({"event": S["event"], "spo2": S["spo2"], "pleth": S.pop("pleth_e5")}, E5_FS)
    night25[pid]["event"], night25[pid]["anomaly"] = S["event"], S["anomaly"]
rows = []
for pid in PIDS:
    a, b = night80[pid], night25[pid]
    both = np.isfinite(a["pr"]) & np.isfinite(b["pr"])
    rows.append({"patient_id": pid, "clean PPG seconds, 80 Hz": a["ppg_ok_s"].mean(),
                 "clean PPG seconds, 25 Hz": b["ppg_ok_s"].mean(),
                 "beats found, 25 / 80 Hz": len(b["beats"]["t"]) / max(len(a["beats"]["t"]), 1),
                 "pulse rate difference (median abs., bpm)": np.median(np.abs(a["pr"][both] - b["pr"][both]))
                 if both.any() else np.nan})
e5_signals = pd.DataFrame(rows).set_index("patient_id")
e5_signals.round(4).to_csv(OUT / "e5_signals.csv")
print("Per patient, median over the 30 nights:")
display(e5_signals.median().round(3))

try:
    # everything below reads `night`, `F`, NIGHT_RESP_MED and the feature cache: point them at the 25 Hz run
    night = night25
    NIGHT_RESP_MED = {p: {k: np.nanmedian(S[f"resp_{k}"]) for k in ("amp", "ibi", "base")} for p, S in night.items()}
    _feat_cache.clear()

    # 2. Which expert events pass the quality check at 25 Hz
    exp25 = pd.DataFrame([{"type": t, **typing_qc(pid, a, e)} for pid, evs in true_events.items() for a, e, t in evs])
    e5_usable = pd.DataFrame({"events": expert.type.value_counts(),
                              "usable at 80 Hz": expert[expert.usable].type.value_counts(),
                              "usable at 25 Hz": exp25[exp25.usable].type.value_counts()}).reindex(order)
    e5_usable.to_csv(OUT / "e5_usable_events.csv")
    display(e5_usable)

    # 3. Typing the same expert-marked apneas (E5 against E3, and PPG only at both rates)
    Xa25 = pd.DataFrame([event_features(r.patient_id, r.onset_s, r.offset_s)
                         for r in tqdm(apn.itertuples(), total=len(apn), desc="E5: stage 2 features (expert apneas)")],
                        columns=TYP_FEATURES)
    e5_pred = {"E2 PPG only, 80 Hz": signal_pred["E2 PPG only"],
               "E2 PPG only, 25 Hz": cross_validate(Xa25[signal_sets["E2 PPG only"]]),
               "E3 PPG + SpO2, 80 Hz": signal_pred["E3 PPG + SpO2"],
               "E5 PPG + SpO2, 25 Hz": cross_validate(Xa25)}

    # 4. The whole pipeline at 25 Hz
    F = stage1_table("E5: stage 1 features")
    run25 = run_two_stage(Xa25, verbose=False)
    summary25 = pipeline_summary(run25["prob"], run25["dets"], run25["ref_decision"], F)
    nightly25 = night_table(run25["dets"], F)
finally:
    night, F, NIGHT_RESP_MED = night80, F80, resp_med80
    _feat_cache.clear()
    _feat_cache.update(cache80)

e5_typing = pd.DataFrame([{"experiment": k, **typing_summary(*v)} for k, v in e5_pred.items()]
                         ).set_index("experiment").round(3)
e5_typing.to_csv(OUT / "e5_expert_events.csv")
display(e5_typing)

rng = np.random.default_rng(SEED)
pairs = {"E5 - E3 (PPG + SpO2, 25 - 80 Hz)": ("E5 PPG + SpO2, 25 Hz", "E3 PPG + SpO2, 80 Hz"),
         "E2 at 25 Hz - E2 at 80 Hz (PPG only)": ("E2 PPG only, 25 Hz", "E2 PPG only, 80 Hz")}
boot = {k: [] for k in pairs}
for _ in range(1000):
    idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
    if len(np.unique(ya[idx])) < 3:
        continue
    val = {}
    for name, (every, _) in e5_pred.items():
        pr, yy = every[idx], ya[idx]
        val[name] = np.array([balanced_accuracy_score(yy, pr), f1_score(yy, pr, labels=CLASSES, average="macro"),
                              (pr[yy == "CA"] == "CA").mean(), (pr[yy == "MA"] == "MA").mean()])
    for k, (a, b) in pairs.items():
        boot[k].append(val[a] - val[b])
e5_diff = pd.DataFrame({k: {m: f"{np.mean(v, 0)[i]:+.3f} [{np.percentile(v, 2.5, 0)[i]:+.3f}, "
                               f"{np.percentile(v, 97.5, 0)[i]:+.3f}]"
                            for i, m in enumerate(("balanced accuracy", "macro-F1", "recall CA", "recall MA"))}
                        for k, v in ((k, np.array(v)) for k, v in boot.items())}).T
e5_diff.to_csv(OUT / "e5_bootstrap.csv")
display(e5_diff)

summary80 = pipeline_summary(prob, dets, apn.decision.to_numpy(), F)
e5_pipeline = pd.DataFrame({"80 Hz": summary80, "25 Hz": summary25})
e5_pipeline.to_csv(OUT / "e5_pipeline.csv")
display(e5_pipeline)
nightly25.to_csv(OUT / "e5_night_summary.csv", index=False)
run25["dets"].to_csv(OUT / "e5_detections.csv", index=False)

# %% [markdown]
# ## 11. E4: the effort belts as an upper bound (`implementation plan.md`)
# The plan's E4 adds the thoracic and abdominal effort belts (10 Hz, recorded in the same PSG) to E3. A watch has
# no belts, so this is not a candidate model: it shows how much typing would improve with a direct measure of
# breathing effort, i.e. how much of the remaining error comes from PPG and SpO2 seeing effort only indirectly.
# Same M2 model, same 2,772 expert-marked apneas, same folds; only the inputs change.
#
# Belt features follow the PPG ones (section 6). Each belt is band-passed to the breathing band (0.1-1 Hz) and
# scaled by its own median over the night; thorax + abdomen is added as a third signal (the sum stays large when
# the belts move together and shrinks when they move against each other). For each signal, with the event's
# 30 s baseline:
#
# * breathing amplitude during the event, its first and last third against the baseline (mixed: no effort
#   first, effort later), second half against first half, and recovery against the event;
# * the same amplitude against the patient's whole night, and the share of event seconds with almost no
#   movement (5 s amplitude below a quarter of the baseline or of the night);
# * thorax-abdomen correlation before and during the event (paradoxical movement in obstruction), the sum
#   against the two parts, and the larger of the two belts' amplitudes (any belt moving = effort).
#
# Three inputs are compared: **E3** (PPG + SpO2), **E4** (E3 + belts) and **belts only** (with event duration),
# with 95 % patient-bootstrap intervals for the differences.

# %%
SOS_BELT = butter(2, (0.1, 1.0), btype="bandpass", fs=BELT_FS, output="sos")


def belt_signals(raw: dict) -> dict:
    """Breathing-band thorax, abdomen and their sum, each scaled by its median absolute value over the night."""
    out = {}
    for k in ("thorax", "abdomen"):
        x = np.asarray(raw[k], float)
        x = np.where(np.isfinite(x), x, np.nanmedian(x))
        y = sosfiltfilt(SOS_BELT, x - x.mean())
        out[k] = (y / (np.median(np.abs(y)) + 1e-9)).astype(np.float32)
    out["sum"] = out["thorax"] + out["abdomen"]
    out["night_std"] = {k: float(np.median(out[k][:len(out[k]) // 300 * 300].reshape(-1, 300).std(1)))
                        for k in ("thorax", "abdomen", "sum")}      # median 30 s amplitude over the night
    return out


def belt_std(y, a, b):
    a, b = int(round(a * BELT_FS)), int(round(b * BELT_FS))
    return float(np.std(y[a:b])) if b - a >= 2 * BELT_FS else np.nan


def belt_corr(a, b):
    ok = len(a) >= 2 * BELT_FS and a.std() > 0 and b.std() > 0
    return float(np.corrcoef(a, b)[0, 1]) if ok else np.nan


def belt_features(pid, on_abs, off_abs) -> dict:
    B = belts[pid]
    w0, w1 = window(pid, on_abs, off_abs)
    on, off = on_abs - w0, off_abs - w0
    d, f = off - on, {}
    for k in ("thorax", "abdomen", "sum"):
        y = B[k][w0 * BELT_FS:w1 * BELT_FS]
        base, night_amp = belt_std(y, 0, on), B["night_std"][k]
        f[f"belt_{k}_evt_vs_base"] = logratio(belt_std(y, on, off), base)
        f[f"belt_{k}_first_vs_base"] = logratio(belt_std(y, on, on + d / 3), base)
        f[f"belt_{k}_last_vs_base"] = logratio(belt_std(y, off - d / 3, off), base)
        f[f"belt_{k}_late_vs_early"] = logratio(belt_std(y, on + d / 2, off), belt_std(y, on, on + d / 2))
        f[f"belt_{k}_rec_vs_evt"] = logratio(belt_std(y, off, off + 15), belt_std(y, on, off))
        f[f"belt_{k}_evt_vs_night"] = logratio(belt_std(y, on, off), night_amp)
        env = (pd.Series(y).rolling(5 * BELT_FS, center=True, min_periods=BELT_FS).std()
               .to_numpy()[on * BELT_FS:off * BELT_FS])
        f[f"belt_{k}_flat_frac"] = float((env < 0.25 * base).mean()) if np.isfinite(base) and len(env) else np.nan
        f[f"belt_{k}_flat_frac_night"] = float((env < 0.25 * night_amp).mean()) if len(env) else np.nan
    t, a = B["thorax"][w0 * BELT_FS:w1 * BELT_FS], B["abdomen"][w0 * BELT_FS:w1 * BELT_FS]
    f["belt_corr_base"] = belt_corr(t[:on * BELT_FS], a[:on * BELT_FS])
    f["belt_corr_evt"] = belt_corr(t[on * BELT_FS:off * BELT_FS], a[on * BELT_FS:off * BELT_FS])
    f["belt_corr_change"] = f["belt_corr_evt"] - f["belt_corr_base"]
    f["belt_sum_vs_parts_evt"] = logratio(belt_std(B["sum"][w0 * BELT_FS:w1 * BELT_FS], on, off),
                                          belt_std(t, on, off) + belt_std(a, on, off))
    f["belt_any_evt_vs_base"] = np.nanmax([f["belt_thorax_evt_vs_base"], f["belt_abdomen_evt_vs_base"], -np.inf])
    f["belt_any_last_vs_base"] = np.nanmax([f["belt_thorax_last_vs_base"], f["belt_abdomen_last_vs_base"], -np.inf])
    f["belt_both_flat_frac"] = np.nanmin([f["belt_thorax_flat_frac"], f["belt_abdomen_flat_frac"], np.inf])
    return {k: (np.nan if np.isinf(v) else v) for k, v in f.items()}


belts = {pid: belt_signals(effort_raw.pop(pid)) for pid in tqdm(PIDS, desc="E4: effort belts")}
Xb = pd.DataFrame([belt_features(r.patient_id, r.onset_s, r.offset_s)
                   for r in tqdm(apn.itertuples(), total=len(apn), desc="E4: belt features (expert apneas)")])
BELT_FEATURES = list(Xb.columns)
display(pd.concat([Xb, apn["type"]], axis=1).groupby("type")[
    ["belt_sum_evt_vs_night", "belt_sum_first_vs_base", "belt_sum_last_vs_base", "belt_sum_late_vs_early",
     "belt_both_flat_frac", "belt_corr_evt"]].median().reindex(CLASSES).T.round(2))

e4_pred = {"E3 PPG + SpO2": signal_pred["E3 PPG + SpO2"],
           "E4 PPG + SpO2 + belts": cross_validate(pd.concat([Xa, Xb], axis=1)),
           "belts only": cross_validate(pd.concat([Xa[["duration_s"]], Xb], axis=1))}
e4_typing = pd.DataFrame([{"experiment": k, **typing_summary(*v)} for k, v in e4_pred.items()]
                         ).set_index("experiment").round(3)
e4_typing.to_csv(OUT / "e4_expert_events.csv")
print(f"{len(BELT_FEATURES)} belt features; {len(apn)} expert apneas")
display(e4_typing)

e4_conf = pd.concat({k: pd.crosstab(pd.Series(ya, name="expert"), pd.Series(v[0], name="predicted"))
                     .reindex(index=CLASSES, columns=CLASSES, fill_value=0) for k, v in e4_pred.items()})
e4_conf.to_csv(OUT / "e4_confusion.csv")
display(e4_conf)

rng = np.random.default_rng(SEED)
pairs = {"E4 - E3 (belts added)": ("E4 PPG + SpO2 + belts", "E3 PPG + SpO2"),
         "belts only - E3": ("belts only", "E3 PPG + SpO2")}
boot = {k: [] for k in pairs}
for _ in range(1000):
    idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
    if len(np.unique(ya[idx])) < 3:
        continue
    val = {}
    for name, (every, _) in e4_pred.items():
        pr, yy = every[idx], ya[idx]
        val[name] = np.array([balanced_accuracy_score(yy, pr), f1_score(yy, pr, labels=CLASSES, average="macro"),
                              (pr[yy == "CA"] == "CA").mean(), (pr[yy == "MA"] == "MA").mean()])
    for k, (a, b) in pairs.items():
        boot[k].append(val[a] - val[b])
e4_diff = pd.DataFrame({k: {m: f"{np.mean(v, 0)[i]:+.3f} [{np.percentile(v, 2.5, 0)[i]:+.3f}, "
                               f"{np.percentile(v, 97.5, 0)[i]:+.3f}]"
                            for i, m in enumerate(("balanced accuracy", "macro-F1", "recall CA", "recall MA"))}
                        for k, v in ((k, np.array(v)) for k, v in boot.items())}).T
e4_diff.to_csv(OUT / "e4_bootstrap.csv")
display(e4_diff)

# %% [markdown]
# ## 12. Remaining items of the OSASUD Classification Plan
# Four items of the plan (and of samsung.pdf's feature list) were still open. All use the feature model M2 on the
# same 2,772 expert-marked apneas and folds as section 8.5, so every comparison is paired with E3.
#
# * **Pulse-rate variability and pulse shape** (plan section 4: "pulse rate variability", priority high;
#   samsung.pdf "From PPG": HRV, pulse morphology). Pulse-rate variability: RMSSD and SDNN of the plausible
#   pulse intervals during the event against the 30 s baseline, and RMSSD in the 30 s recovery against the event.
#   Pulse shape per beat (section 3): rise time from foot to peak and width at half amplitude; their medians during
#   the event and in recovery against the baseline, and second half against first half.
# * **Patient balancing** (plan section 7: "reduce excessive influence from individual patients"). Three
#   patients have about two thirds of the mixed apneas. Each training event is weighted by
#   1 / (events of its type from the same patient), so every patient counts the same within a type ("full"),
#   or by the square root of that ("square root"); the weights are then scaled so the three types weigh the same.
#   The same weights are used in the inner split that sets the indeterminate threshold.
# * **Coverage per type** (plan section 8: "report coverage for each class to show whether the model often skips
#   mixed events"): with the indeterminate option, the share of each type that is given a subtype.
# * **Variation across patients** (plan's closing paragraph: "report the size of the improvement and how much it
#   varies across patients"): per-patient recall for M2, and, when the deep models were run (section 8.7, 8.9),
#   per-patient mixed-apnea recall of M6 against M5 for patients with at least 5 mixed apneas.

# %%
def prv(ibi, t, a, b, kind):
    m = (t >= a) & (t < b) & np.isfinite(ibi)
    x = ibi[m]
    if len(x) < 4:
        return np.nan
    return float(np.sqrt(np.mean(np.diff(x) ** 2))) if kind == "rmssd" else float(np.std(x))


def seg_mean(y, t, a, b):
    m = (t >= a) & (t < b) & np.isfinite(y)
    return float(np.mean(y[m])) if m.sum() >= 3 else np.nan


def pulse_features(pid, on_abs, off_abs) -> dict:
    """Pulse-rate variability and pulse shape during the event against the baseline (plan section 4)."""
    S = night[pid]
    w0, w1 = window(pid, on_abs, off_abs)
    on, off = on_abs - w0, off_abs - w0
    mid = (on + off) / 2
    b = S["beats"]
    m = (b["t"] >= w0) & (b["t"] < w1)
    t, ibi = b["t"][m] - w0, b["ibi"][m].copy()
    ibi[(ibi < QC_PULSE_INTERVAL_S[0]) | (ibi > QC_PULSE_INTERVAL_S[1])] = np.nan
    f = {"prv_rmssd_evt_vs_base": logratio(prv(ibi, t, on, off, "rmssd"), prv(ibi, t, 0, on, "rmssd")),
         "prv_sdnn_evt_vs_base": logratio(prv(ibi, t, on, off, "sdnn"), prv(ibi, t, 0, on, "sdnn")),
         "prv_rmssd_rec_vs_evt": logratio(prv(ibi, t, off, off + 30, "rmssd"), prv(ibi, t, on, off, "rmssd"))}
    for k in ("rise", "width"):          # means, not medians: both come in steps of one sample (12.5 ms)
        v = b[k][m]
        base = seg_mean(v, t, 0, on)
        f[f"pulse_{k}_evt_vs_base"] = logratio(seg_mean(v, t, on, off), base)
        f[f"pulse_{k}_rec_vs_base"] = logratio(seg_mean(v, t, off, off + 30), base)
        f[f"pulse_{k}_late_vs_early"] = logratio(seg_mean(v, t, mid, off), seg_mean(v, t, on, mid))
    return f


def patient_weights(y, g, power):
    """1 / (events of the same type from the same patient) ** power, scaled so the three types weigh the same."""
    w = np.ones(len(y))
    for c in CLASSES:
        m = y == c
        if m.any():
            _, inv, cnt = np.unique(g[m], return_inverse=True, return_counts=True)
            wc = cnt[inv].astype(float) ** -power
            w[m] = wc / wc.sum() * len(y) / len(CLASSES)
    return w


def cross_validate_weighted(X, power):
    """cross_validate with patient-balanced sample weights (class balance comes from the weights)."""
    every, withheld = np.empty(len(apn), object), np.empty(len(apn), object)
    model_fn = lambda: typ_model().set_params(class_weight=None)
    for k in range(5):
        tr = (apn.fold != k).to_numpy()
        Xt, yt, gt = X[tr].reset_index(drop=True), ya[tr], ga[tr]
        p_in = np.zeros((len(Xt), len(CLASSES)))
        for itr, iva in StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(Xt, yt, gt):
            mdl = model_fn().fit(Xt.iloc[itr], yt[itr], sample_weight=patient_weights(yt[itr], gt[itr], power))
            p_in[iva] = proba(mdl, Xt.iloc[iva], CLASSES)
        tau = choose_tau(p_in, yt, CLASSES)
        mdl = model_fn().fit(Xt, yt, sample_weight=patient_weights(yt, gt, power))
        p = proba(mdl, X[~tr], CLASSES)
        every[~tr] = np.array(CLASSES)[p.argmax(1)]
        withheld[~tr] = np.where(p.max(1) >= tau, every[~tr], "INDETERMINATE")
    return every, withheld


Xp = pd.DataFrame([pulse_features(r.patient_id, r.onset_s, r.offset_s)
                   for r in tqdm(apn.itertuples(), total=len(apn), desc="pulse-rate variability and pulse shape")])
display(pd.concat([Xp, apn["type"]], axis=1).groupby("type")[list(Xp.columns)].median().reindex(CLASSES).T.round(3))
X_plus = pd.concat([Xa, Xp], axis=1)
plan_pred = {"E3 (M2, as in section 8.5)": signal_pred["E3 PPG + SpO2"],
             "E3 + pulse-rate variability and pulse shape": cross_validate(X_plus),
             "E3, patient-balanced (full)": cross_validate_weighted(Xa, 1.0),
             "E3, patient-balanced (square root)": cross_validate_weighted(Xa, 0.5)}
plan_table = pd.DataFrame([{"experiment": k, **typing_summary(*v)} for k, v in plan_pred.items()]
                          ).set_index("experiment").round(3)
plan_table.to_csv(OUT / "plan_items_expert_events.csv")
display(plan_table)

# coverage per type (with the indeterminate option)
plan_cov = pd.DataFrame({k: {c: float((v[1][ya == c] != "INDETERMINATE").mean()) for c in CLASSES}
                         for k, v in plan_pred.items()}).T.round(3)
plan_cov.columns = [f"coverage {c}" for c in CLASSES]
plan_cov.to_csv(OUT / "plan_items_class_coverage.csv")
display(plan_cov)

rng = np.random.default_rng(SEED)
pat_rows = {p: np.flatnonzero(ga == p) for p in np.unique(ga)}
ref = "E3 (M2, as in section 8.5)"
boot = {k: [] for k in plan_pred if k != ref}
for _ in range(1000):
    idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
    if len(np.unique(ya[idx])) < 3:
        continue
    val = {}
    for name, (every, _) in plan_pred.items():
        pr, yy = every[idx], ya[idx]
        val[name] = np.array([balanced_accuracy_score(yy, pr), f1_score(yy, pr, labels=CLASSES, average="macro"),
                              (pr[yy == "CA"] == "CA").mean(), (pr[yy == "MA"] == "MA").mean(),
                              ((pr == "MA") & (yy != "MA")).sum()])
    for k in boot:
        boot[k].append(val[k] - val[ref])
plan_diff = pd.DataFrame({f"{k} - E3": {m: f"{np.mean(v, 0)[i]:+.3f} [{np.percentile(v, 2.5, 0)[i]:+.3f}, "
                                          f"{np.percentile(v, 97.5, 0)[i]:+.3f}]"
                                       for i, m in enumerate(("balanced accuracy", "macro-F1", "recall CA", "recall MA",
                                                              "false MA predictions"))}
                          for k, v in ((k, np.array(v)) for k, v in boot.items())}).T
plan_diff.to_csv(OUT / "plan_items_bootstrap.csv")
display(plan_diff)

# variation across patients: per-patient recall of M2 (E3)
every = plan_pred[ref][0]
per_pat = pd.DataFrame([{"patient_id": p, "fold": fold_of[p],
                         **{f"{c} events": int((ya[r] == c).sum()) for c in CLASSES},
                         **{f"recall {c}": ((every[r] == c) & (ya[r] == c)).sum() / max((ya[r] == c).sum(), 1)
                            if (ya[r] == c).any() else np.nan for c in CLASSES}}
                        for p, r in pat_rows.items()])
per_pat.round(3).to_csv(OUT / "plan_items_per_patient.csv", index=False)
spread = pd.DataFrame({c: {"patients with >= 5 events": int((per_pat[f"{c} events"] >= 5).sum()),
                           "median recall": per_pat.loc[per_pat[f"{c} events"] >= 5, f"recall {c}"].median(),
                           "lowest": per_pat.loc[per_pat[f"{c} events"] >= 5, f"recall {c}"].min(),
                           "highest": per_pat.loc[per_pat[f"{c} events"] >= 5, f"recall {c}"].max(),
                           "patients with recall 0": int((per_pat.loc[per_pat[f"{c} events"] >= 5, f"recall {c}"] == 0).sum())}
                       for c in CLASSES}).T
spread.to_csv(OUT / "plan_items_patient_spread.csv")
display(spread)

# variation across patients of the main comparison (M6 against M5), when the deep models were run
if DEEP_RUN:
    ma_pat = [p for p, r in pat_rows.items() if (ya[r] == "MA").sum() >= 5]
    rows = []
    for label, m5, m6 in (("section 8.7 settings", deep_pred[M5_][0], deep_pred[M6_][0]),
                          ("Optuna settings", opt_pred[M5_, "Optuna"], opt_pred[M6_, "Optuna"])):
        for p in ma_pat:
            r = pat_rows[p][ya[pat_rows[p]] == "MA"]
            rows.append({"settings": label, "patient_id": p, "MA events": len(r),
                         "recall MA, M5": (m5[r] == "MA").mean(), "recall MA, M6": (m6[r] == "MA").mean(),
                         "false MA, M5": int(((m5[pat_rows[p]] == "MA") & (ya[pat_rows[p]] != "MA")).sum()),
                         "false MA, M6": int(((m6[pat_rows[p]] == "MA") & (ya[pat_rows[p]] != "MA")).sum())})
    m6_pat = pd.DataFrame(rows)
    m6_pat["M6 - M5"] = m6_pat["recall MA, M6"] - m6_pat["recall MA, M5"]
    m6_pat.round(3).to_csv(OUT / "plan_items_m6_vs_m5_per_patient.csv", index=False)
    display(m6_pat.round(3))
    display(m6_pat.groupby("settings").agg(patients=("patient_id", "size"),
                                           M6_better=("M6 - M5", lambda d: int((d > 0).sum())),
                                           M6_worse=("M6 - M5", lambda d: int((d < 0).sum())),
                                           median_difference=("M6 - M5", "median"),
                                           lowest=("M6 - M5", "min"), highest=("M6 - M5", "max")).round(3))
else:
    print("Deep models not run (no GPU): the per-patient M6 against M5 comparison is skipped.")

# %% [markdown]
# ## 13. Three further checks suggested by samsung.pdf
# samsung.pdf names three things the sections above did not cover yet. None changes the pipeline.
#
# * **Whole-night oxygen desaturation index as an input** ("From red/IR PPG: ... oxygen desaturation index").
#   Section 9 compares the night's ODI3 with the expert AHI; here it is added to the E3 event features (every event
#   of a night gets that night's value), with M2 on the same apneas and folds as section 12.
# * **UCD Sleep Apnea Database, SpO2 only** ("UCD = excellent OSA/CSA labels, but not ideal for your PPG model":
#   it has no PPG waveform). 25 overnight PSGs (St Vincent's University Hospital / University College Dublin) with
#   expert obstructive, central and mixed apneas. The extracted windows (30 s before to 60 s after each event) are
#   too short for the +-5 min SpO2 periodicity features, so a *core* SpO2 set is used: event duration, SpO2
#   baseline, drop, timing of the lowest value, desaturation slope and recovery, computed exactly as in section 6
#   (SpO2 averaged to 1 Hz, window cut at 45 s after the event as in OSASUD). M2 is compared in three settings:
#   OSASUD with the core set (same 5 patient folds), UCD alone (5 subject-wise folds), and trained on all OSASUD
#   apneas then tested on UCD (an external test of the SpO2 part of the model).
# * **Simulated apnoea PPG** (PhysioNet, 2026; samsung.pdf: "use this for algorithm development or PPG
#   respiratory-signal extraction rather than final clinical validation"). 20 healthy awake adults, neck PPG at
#   250 Hz, breathing through a CPAP circuit: 80 trials with a voluntary breath hold, 60 of normal breathing. Per
#   trial the photodiode channel with the most regular pulse is used (highest autocorrelation at 0.4-1.6 s),
#   inverted so that peaks are pulses. The section 3 code runs on it twice: with its finger-PPG settings, and
#   adapted to the neck PPG (pulse band 0.7-3 Hz instead of 0.5-8 Hz, beats at least 0.6 heart periods apart,
#   the period taken from the autocorrelation), because the neck signal has several waves per heartbeat and the
#   finger settings count about two beats per heartbeat. Two checks of the PPG-derived respiration (PDR):
#   (1) normal breathing: breathing rate from each PDR signal against the rate from the circuit's differential
#   pressure; (2) breath hold (no breathing effort, as in a central apnea): PDR modulation during the hold against
#   the 20 s before it, compared with normal-breathing trials over the same seconds. The breath-hold times are
#   estimated from the flat differential pressure (`extracted_data/README.md`), found in 72 of the 80 trials.

# %%
EXTRA = ROOT / "extracted_data"
if IN_COLAB and not (EXTRA / "ucddb").exists():
    subprocess.run(["git", "-C", str(ROOT), "sparse-checkout", "add", "extracted_data/ucddb",
                    "extracted_data/simulated_apnoea"], check=True)


def summary_y(y, every, withheld) -> dict:
    """typing_summary for any labels (UCD as well as OSASUD)."""
    _, rec, _, _ = precision_recall_fscore_support(y, every, labels=CLASSES, zero_division=0)
    prec_ma = precision_recall_fscore_support(y, every, labels=["MA"], zero_division=0)[0][0]
    typed = withheld != "INDETERMINATE"
    return {"events": len(y), "accuracy": (every == y).mean(), "balanced accuracy": balanced_accuracy_score(y, every),
            "macro-F1": f1_score(y, every, labels=CLASSES, average="macro"),
            "recall OA": rec[0], "recall CA": rec[1], "recall MA": rec[2], "precision MA": prec_ma,
            "coverage (with indeterminate)": typed.mean(),
            "macro-F1 on typed": f1_score(y[typed], withheld[typed], labels=CLASSES, average="macro")}


def boot_ci(y, every, g, n=1000) -> dict:
    """95 % intervals of balanced accuracy and macro-F1, resampling patients (subjects)."""
    rng = np.random.default_rng(SEED)
    rows = {p: np.flatnonzero(g == p) for p in np.unique(g)}
    vals = []
    for _ in range(n):
        idx = np.concatenate([rows[p] for p in rng.choice(list(rows), len(rows))])
        if len(np.unique(y[idx])) < 3:
            continue
        vals.append((balanced_accuracy_score(y[idx], every[idx]),
                     f1_score(y[idx], every[idx], labels=CLASSES, average="macro")))
    lo, hi = np.percentile(vals, 2.5, 0), np.percentile(vals, 97.5, 0)
    return {"balanced accuracy 95% CI": f"{lo[0]:.3f}-{hi[0]:.3f}", "macro-F1 95% CI": f"{lo[1]:.3f}-{hi[1]:.3f}"}


# 13.1 whole-night ODI3 as a typing input
night_odi = {p: odi3(night[p]["spo2"]) for p in PIDS}
X_odi = Xa.assign(night_odi3=apn.patient_id.map(night_odi).to_numpy())
odi_pred = {ref: plan_pred[ref], "E3 + whole-night ODI3": cross_validate(X_odi)}
odi_table = pd.DataFrame([{"experiment": k, **typing_summary(*v)} for k, v in odi_pred.items()]
                         ).set_index("experiment").round(3)
rng = np.random.default_rng(SEED)
odi_boot = []
for _ in range(1000):
    idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
    if len(np.unique(ya[idx])) < 3:
        continue
    v = [np.array([balanced_accuracy_score(ya[idx], e[idx]), f1_score(ya[idx], e[idx], labels=CLASSES, average="macro"),
                   (e[idx][ya[idx] == "CA"] == "CA").mean(), (e[idx][ya[idx] == "MA"] == "MA").mean()])
         for e in (odi_pred["E3 + whole-night ODI3"][0], odi_pred[ref][0])]
    odi_boot.append(v[0] - v[1])
odi_boot = np.array(odi_boot)
odi_diff = pd.DataFrame({"E3 + whole-night ODI3 - E3": {
    m: f"{odi_boot[:, i].mean():+.3f} [{np.percentile(odi_boot[:, i], 2.5):+.3f}, {np.percentile(odi_boot[:, i], 97.5):+.3f}]"
    for i, m in enumerate(("balanced accuracy", "macro-F1", "recall CA", "recall MA"))}}).T
odi_table.to_csv(OUT / "extra_odi_expert_events.csv")
odi_diff.to_csv(OUT / "extra_odi_bootstrap.csv")
print("Whole-night ODI3 per patient: median", round(float(np.median(list(night_odi.values()))), 1), "per hour")
display(odi_table)
display(odi_diff)


# 13.2 UCD Sleep Apnea Database, SpO2 only
SPO2_CORE = ["duration_s", "spo2_base", "spo2_drop", "spo2_nadir_after_offset_s", "spo2_desat_slope", "spo2_recovery"]


def spo2_core(sp, on, off) -> dict:
    """The SpO2 features of section 6 (event_features), for any 1 Hz SpO2 window starting BASELINE_S before onset."""
    base = np.nanmedian(sp[:on]) if np.isfinite(sp[:on]).any() else np.nan
    after = sp[on:]
    f = {"duration_s": off - on}
    if np.isfinite(after).any() and np.isfinite(base):
        i = int(np.nanargmin(after))
        f.update(spo2_base=base, spo2_drop=base - after[i], spo2_nadir_after_offset_s=on + i - off,
                 spo2_desat_slope=(base - after[i]) / (i + 1), spo2_recovery=np.nanmax(after[i:]) - after[i])
    else:
        f.update({c: np.nan for c in SPO2_CORE[1:]})
    return f


# the re-implementation must give the OSASUD values of section 6 exactly
chk = pd.DataFrame([spo2_core(night[r.patient_id]["spo2"][slice(*window(r.patient_id, r.onset_s, r.offset_s))],
                              r.onset_s - window(r.patient_id, r.onset_s, r.offset_s)[0],
                              r.offset_s - window(r.patient_id, r.onset_s, r.offset_s)[0])
                    for r in apn.itertuples()])
assert np.allclose(chk[SPO2_CORE].to_numpy(float), Xa[SPO2_CORE].to_numpy(float), equal_nan=True)

uev = pd.read_csv(EXTRA / "ucddb" / "events_all.csv")
uev = uev[uev["class"].isin(CLASSES) & uev.inside_recording].reset_index(drop=True)
urows = []
for r, cls in zip(uev.itertuples(), uev["class"]):
    z = np.load(EXTRA / "ucddb" / r.npz_file)
    fs = int(round(float(z["SpO2_fs"])))
    x = z["SpO2"].astype(float)
    x[(x < QC_SPO2_VALID[0]) | (x > QC_SPO2_VALID[1])] = np.nan
    x = x[:len(x) // fs * fs].reshape(-1, fs)
    cnt = np.isfinite(x).sum(1)
    sp = np.where(cnt > 0, np.nansum(x, 1) / np.maximum(cnt, 1), np.nan)      # 1 Hz, like OSASUD
    on, off = int(z["onset_in_window_s"]), int(z["offset_in_window_s"])
    sp = sp[:off + RECOVERY_S]
    urows.append({"subject": r.subject, "type": cls, **spo2_core(sp, on, off),
                  "usable": bool(np.isnan(sp).mean() <= QC_MAX_SPO2_MISSING and on == BASELINE_S)})
ucd = pd.DataFrame(urows)
ucd = ucd[ucd.usable].reset_index(drop=True)
yu, gu, Xu = ucd["type"].to_numpy(), ucd["subject"].to_numpy(), ucd[SPO2_CORE]
display(ucd.groupby("type").agg(events=("type", "size"), subjects=("subject", "nunique")).reindex(CLASSES))

every_u, withheld_u = np.empty(len(ucd), object), np.empty(len(ucd), object)
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xu, yu, gu):
    model, tau = fit_stage2(Xu.iloc[tr].reset_index(drop=True), yu[tr], gu[tr], CLASSES)
    p = proba(model, Xu.iloc[te], CLASSES)
    every_u[te] = np.array(CLASSES)[p.argmax(1)]
    withheld_u[te] = np.where(p.max(1) >= tau, every_u[te], "INDETERMINATE")
model, tau = fit_stage2(Xa[SPO2_CORE], ya, ga, CLASSES)          # all OSASUD apneas -> UCD
p = proba(model, Xu, CLASSES)
every_x = np.array(CLASSES)[p.argmax(1)]
withheld_x = np.where(p.max(1) >= tau, every_x, "INDETERMINATE")
core_osasud = cross_validate(Xa[SPO2_CORE])

ucd_pred = {"OSASUD, core SpO2 set (5 patient folds)": (ya, ga, *core_osasud),
            "OSASUD, E1 SpO2 set of section 8.5 (5 patient folds)": (ya, ga, *signal_pred["E1 SpO2 only"]),
            "UCD, core SpO2 set (5 subject folds)": (yu, gu, every_u, withheld_u),
            "Trained on OSASUD, tested on UCD (core SpO2 set)": (yu, gu, every_x, withheld_x)}
ucd_table = pd.DataFrame([{"setting": k, **summary_y(y, e, w), **boot_ci(y, e, g)}
                          for k, (y, g, e, w) in ucd_pred.items()]).set_index("setting").round(3)
ucd_table.to_csv(OUT / "extra_ucd_spo2_only.csv")
print(f"UCD majority class: {pd.Series(yu).value_counts().idxmax()} "
      f"({pd.Series(yu).value_counts(normalize=True).max():.1%} of usable apneas)")
display(ucd_table)
ucd_conf = pd.crosstab(pd.Series(yu, name="expert"), pd.Series(every_x, name="predicted")
                       ).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
ucd_conf.to_csv(OUT / "extra_ucd_confusion_osasud_to_ucd.csv")
display(ucd_conf)


# 13.3 Simulated apnoea: PPG-derived respiration on breath holds
SIM, SIM_FS = EXTRA / "simulated_apnoea", 250
SIM_CHANNELS = [f"ppg_{c}_pd{i}" for c in ("ir", "red") for i in range(1, 5)]
SIM_BAND = (0.7, 3.0)                 # adapted pulse band for the neck PPG
SOS_SIM = butter(3, SIM_BAND, btype="bandpass", fs=SIM_FS, output="sos")
SIM_SETTINGS = {"section 3 settings (finger PPG)": {},
                "adapted to the neck PPG": {"band": SIM_BAND}}


def pulse_period(y):
    """Heart period from the autocorrelation of the 0.7-3 Hz band (lags 0.4-1.6 s) and the peak's height."""
    x = sosfiltfilt(SOS_SIM, y - y.mean())[5 * SIM_FS:]
    x = (x - x.mean()) / (x.std() + 1e-12)
    n = len(x)
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * n)) ** 2)[:n] / (n - np.arange(n))
    lags = np.arange(int(0.4 * SIM_FS), int(1.6 * SIM_FS) + 1)
    return lags[ac[lags].argmax()] / SIM_FS, float(ac[lags].max())


def sim_trial(z):
    """The photodiode channel with the most regular pulse, run through process_night (section 3) twice."""
    t = z["ppg_time_s"].astype(float)
    n = int(t[-1])
    grid = np.arange(n * SIM_FS) / SIM_FS
    best = None
    for ch in SIM_CHANNELS:
        y = -np.interp(grid, t, z[ch].astype(float))        # light falls as blood volume rises: invert
        y = (y - np.median(y)) / (np.subtract(*np.percentile(y, [75, 25])) + 1e-12) * 20 + 100
        period, strength = pulse_period(y)
        if best is None or strength > best[3]:
            best = (ch, y, period, strength)
    ch, y, period, strength = best
    S = {name: process_night({"event": np.zeros(n), "spo2": np.full(n, np.nan), "pleth": y}, SIM_FS,
                             min_ibi=0.6 * period if kw else None, **kw)
         for name, kw in SIM_SETTINGS.items()}
    return n, ch, period, S


def pdr_signals(S, n) -> dict:
    """The three PPG-derived respiration signals at 4 Hz, as in event_features (section 6)."""
    grid = np.arange(n * SURR_FS) / SURR_FS
    b = S["beats"]
    plaus = (b["ibi"] >= QC_PULSE_INTERVAL_S[0]) & (b["ibi"] <= QC_PULSE_INTERVAL_S[1])
    out = {}
    for k in ("amp", "ibi", "base"):
        ok = np.isfinite(b[k]) & (plaus if k == "ibi" else True)
        out[k] = np.full(len(grid), np.nan)
        if ok.sum() >= 4:
            y = np.interp(grid, b["t"][ok], b[k][ok])
            out[k] = sosfiltfilt(SOS_RESP, y - y.mean())
    return out


def breath_rate(y):
    """Dominant breathing frequency (0.1-0.5 Hz) of a 4 Hz signal, in breaths per minute."""
    y = y[np.isfinite(y)]
    if len(y) < 20 * SURR_FS:
        return np.nan
    spec = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(len(y)), 8192))
    f = np.fft.rfftfreq(8192, 1 / SURR_FS)
    band = (f >= 0.1) & (f <= 0.5)
    return float(f[band][spec[band].argmax()] * 60)


trials = pd.read_csv(SIM / "trials.csv")
holds = trials[trials.condition == "apnea"].dropna(subset=["est_apnea_start_s"])
H0, H1 = float(holds.est_apnea_start_s.median()), float(holds.est_apnea_end_s.median())
sim_rows = []
for r in tqdm(trials.itertuples(), total=len(trials), desc="simulated apnoea trials"):
    z = np.load(SIM / r.npz_file)
    n, ch, period, SS = sim_trial(z)
    grid = np.arange(n * SURR_FS) / SURR_FS
    y = np.interp(grid, z["pq_time_s"], z["diff_pressure_cmH2O"])
    rate_ref = breath_rate(sosfiltfilt(SOS_RESP, y - y.mean()))       # the circuit's breathing signal (reference)
    a, e = (r.est_apnea_start_s, r.est_apnea_end_s) if r.condition == "apnea" else (H0, H1)
    for name, S in SS.items():
        sig = pdr_signals(S, n)
        ibi = S["beats"]["ibi"]
        ibi = ibi[(ibi >= QC_PULSE_INTERVAL_S[0]) & (ibi <= QC_PULSE_INTERVAL_S[1])]
        row = {"settings": name, "trial": r.trial, "subject": r.subject, "condition": r.condition, "channel": ch,
               "heart_rate_autocorr": 60 / period, "heart_rate_beats": 60 / np.median(ibi) if len(ibi) else np.nan,
               "rate_pressure": rate_ref, **{f"rate_{k}": breath_rate(v) for k, v in sig.items()}}
        if np.isfinite(a) and e - a >= 8 and a >= 8:      # hold (or the same seconds) against the 20 s before it
            for k, v in sig.items():
                row[f"{k}_hold_vs_before"] = logratio(seg_std(v, grid, a + 2, e), seg_std(v, grid, max(0, a - 20), a))
        sim_rows.append(row)
sim = pd.DataFrame(sim_rows)
sim["max_hold_vs_before"] = sim[[f"{k}_hold_vs_before" for k in ("amp", "ibi", "base")]].max(1, skipna=False)
sim.round(3).to_csv(OUT / "extra_sim_trials.csv", index=False)

rate_rows, hold_rows = [], []
for name, d in sim.groupby("settings", sort=False):
    normal = d[d.condition == "normal"]
    hr_err = (d.heart_rate_beats - d.heart_rate_autocorr).abs()
    for k in ("amp", "ibi", "base"):
        err = (normal[f"rate_{k}"] - normal.rate_pressure).abs()
        rate_rows.append({"settings": name, "PDR signal": k, "trials": int(err.notna().sum()),
                          "heart rate from beats vs autocorrelation, median abs. difference (bpm)": hr_err.median(),
                          "breathing rate, median abs. error (breaths/min)": err.median(),
                          "breathing rate within 2 breaths/min": (err <= 2).mean()})
    for k in ("amp", "ibi", "base", "max"):
        c = f"{k}_hold_vs_before"
        h, nb = d.loc[d.condition == "apnea", c].dropna(), d.loc[d.condition == "normal", c].dropna()
        dd = d.dropna(subset=[c])
        rng, aucs = np.random.default_rng(SEED), []
        subj = {u: np.flatnonzero(dd.subject.to_numpy() == u) for u in dd.subject.unique()}
        for _ in range(1000):                              # resample subjects
            idx = np.concatenate([subj[u] for u in rng.choice(list(subj), len(subj))])
            yy = (dd.condition.to_numpy()[idx] == "apnea")
            if 0 < yy.sum() < len(yy):
                aucs.append(roc_auc_score(yy, -dd[c].to_numpy()[idx]))
        hold_rows.append({"settings": name, "PDR signal": "strongest of the three" if k == "max" else k,
                          "breath holds": len(h), "normal trials": len(nb),
                          "median log ratio, hold": h.median(), "median log ratio, normal": nb.median(),
                          "share with a drop, hold": (h < 0).mean(), "share with a drop, normal": (nb < 0).mean(),
                          "AUROC (drop = breath hold)": roc_auc_score(np.r_[np.ones(len(h)), np.zeros(len(nb))],
                                                                      -np.r_[h, nb]),
                          "AUROC 95% CI": f"{np.percentile(aucs, 2.5):.2f}-{np.percentile(aucs, 97.5):.2f}"})
sim_rate = pd.DataFrame(rate_rows).set_index(["settings", "PDR signal"]).round(3)
sim_hold = pd.DataFrame(hold_rows).set_index(["settings", "PDR signal"]).round(3)
sim_rate.to_csv(OUT / "extra_sim_breathing_rate.csv")
sim_hold.to_csv(OUT / "extra_sim_breath_hold.csv")
print("Normal breathing: median rate from the pressure signal",
      round(sim.loc[sim.condition == "normal", "rate_pressure"].median(), 1), "breaths/min; median heart rate",
      round(sim.heart_rate_autocorr.median(), 1), "bpm (autocorrelation)")
print(f"Breath holds with estimated times: {len(holds)} of {(trials.condition == 'apnea').sum()}; normal trials "
      f"use the median hold seconds {H0:.0f}-{H1:.0f} s")
display(sim_rate)
display(sim_hold)

# %% [markdown]
# ## 14. Lab channels: typing accuracy above 80 % (not a wearable model)
# With PPG and SpO2 the best models type about two thirds of the apneas correctly (E3: 67.0 %, sections 8.4-8.9),
# barely above always answering obstructive (65.4 %). The scorers told the types apart from the nasal airflow and
# the effort belts; with the belts added, E4 reaches 78.0 % (section 11). This section asks how far typing goes
# when the model sees the same lab channels the scorers saw: **airflow, both belts, snoring, body position and
# SpO2**, no PPG. Same 2,772 expert apneas, same 5 patient folds, every setting fixed in advance or chosen on
# training patients only. It is an upper bound for this dataset, not a wearable model, and it types expert-marked
# apneas (it does not detect them).
#
# * **Gradient boosting on lab features** (105 per apnea). Airflow, thorax, abdomen and thorax + abdomen are
#   band-passed to 0.1-1 Hz and scaled by their median over the night. Per signal: breathing amplitude during the
#   event, in each third and in its first and last 10 s, against the 30 s before and against the night; second half
#   against first half; recovery; share of the event with almost no movement; weakest and strongest 5 s amplitude;
#   *when* effort first comes back (a mixed apnea starts without effort and ends with it); breathing regularity
#   (autocorrelation at 1.5-10 s lags). Also thorax-abdomen correlation (overall and per third), the sum against the
#   parts, effort against airflow (per third), airflow flutter (2-8 Hz, partial obstruction), snoring against the
#   baseline, body position, and SpO2 baseline, drop and nadir timing. HistGradientBoosting (300 trees, learning
#   rate 0.05, 15 leaves, class weights balanced), probabilities averaged over 3 seeds. Shown with all features and
#   with the belts only (+ duration), to compare with E4's belt features.
# * **1-D CNN on the raw lab signals.** Window 30 s before to 90 s after the onset at 10 Hz, 8 channels: airflow,
#   thorax, abdomen, their sum (scaled as above), airflow flutter, snoring (log), SpO2 minus its baseline, and an
#   event mask. Five residual blocks (32-128 filters, kernel 7), mean and max pooling, cross-entropy with
#   square-root class weights, random shifts of up to 3 s and amplitude scaling of 0.8-1.25 as augmentation. For
#   each test fold, three networks (seeds 0-2) are trained, each stopping early on a different training fold held
#   out as validation (accuracy + balanced accuracy); their probabilities are averaged. Needs a GPU (as section 8.7).
# * **Ensemble:** the mean of the gradient-boosting (all features) and CNN probabilities.
#
# Differences against E3 and E4 are paired (same apneas) with 95 % intervals over 1,000 patient resamples.

# %%
LAB_FS, LAB_PRE, LAB_POST = 10, 30, 90          # CNN window: onset - 30 s ... onset + 90 s at 10 Hz
LAB_SOS = {fs: butter(2, (0.1, 1.0), btype="bandpass", fs=fs, output="sos") for fs in (BELT_FS, FLOW_FS)}
LAB_SOS_FLUTTER = butter(3, (2.0, 8.0), btype="bandpass", fs=FLOW_FS, output="sos")
LAB_RATE = {"flow": FLOW_FS, "flutter": FLOW_FS, "thorax": BELT_FS, "abdomen": BELT_FS, "sum": BELT_FS,
            "snore": BELT_FS}


def lab_clean(x):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), x, np.nanmedian(x) if np.isfinite(x).any() else 0.0)


def lab_signals(pid) -> dict:
    """Breathing-band airflow and belts scaled by their night median, flutter and snoring envelopes, position, SpO2."""
    R = lab_raw[pid]
    out = {"n": night[pid]["n"], "spo2": night[pid]["spo2"], "position": np.asarray(R["position"], float)}
    for k, fs in (("flow", FLOW_FS), ("thorax", BELT_FS), ("abdomen", BELT_FS)):
        x = lab_clean(R[k])
        y = sosfiltfilt(LAB_SOS[fs], x - x.mean())
        out[k] = y / (np.median(np.abs(y)) + 1e-9)
    out["sum"] = out["thorax"] + out["abdomen"]
    fl = lab_clean(R["flow"])
    out["flutter"] = (np.abs(sosfiltfilt(LAB_SOS_FLUTTER, fl - fl.mean()))
                      / (np.median(np.abs(fl - np.median(fl))) + 1e-9))
    sn = lab_clean(R["snore"])
    out["snore"] = np.abs(sn - np.median(sn)) / (np.median(np.abs(sn - np.median(sn))) + 1e-9)
    out["night_std"] = {}
    for k in ("flow", "thorax", "abdomen", "sum"):
        m = 30 * LAB_RATE[k]
        out["night_std"][k] = float(np.median(out[k][:len(out[k]) // m * m].reshape(-1, m).std(1)))
    return out


def lab_seg(y, fs, a, b):
    a, b = max(int(round(a * fs)), 0), min(int(round(b * fs)), len(y))
    return y[a:b] if b > a else np.array([])


def lab_std(y, fs, a, b):
    s = lab_seg(y, fs, a, b)
    return float(np.std(s)) if len(s) >= 2 * fs else np.nan


def lab_lr(a, b):
    return float(np.log((a + 1e-6) / (b + 1e-6))) if np.isfinite(a) and np.isfinite(b) else np.nan


def lab_corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 20 and a.std() > 0 and b.std() > 0 else np.nan


def lab_regular(y, fs):
    """Highest autocorrelation at breathing lags (1.5-10 s): high when breaths are regular."""
    if len(y) < 12 * fs or y.std() == 0:
        return np.nan
    y = y - y.mean()
    ac = np.correlate(y, y, "full")[len(y) - 1:] / (y.var() * len(y))
    return float(ac[int(1.5 * fs):int(10 * fs)].max())


def lab_features(L, on, off) -> dict:
    w0, w1 = max(0, on - BASELINE_S), min(L["n"], off + RECOVERY_S)
    o, e = on - w0, off - w0
    d = e - o
    f = {"duration_s": d}
    for k in ("flow", "thorax", "abdomen", "sum", "flutter", "snore"):
        fs = LAB_RATE[k]
        y = L[k][w0 * fs:w1 * fs]
        if k in ("flutter", "snore"):              # envelopes: mean level instead of breathing amplitude
            mb, me = lab_seg(y, fs, 0, o), lab_seg(y, fs, o, e)
            base = np.mean(mb) if len(mb) else np.nan
            f[f"{k}_evt_vs_base"] = lab_lr(np.mean(me) if len(me) else np.nan, base)
            f[f"{k}_evt_level"] = float(np.mean(me)) if len(me) else np.nan
            for i in range(3):
                s = lab_seg(y, fs, o + i * d / 3, o + (i + 1) * d / 3)
                f[f"{k}_third{i + 1}_vs_base"] = lab_lr(np.mean(s) if len(s) else np.nan, base)
            continue
        base, nt = lab_std(y, fs, 0, o), L["night_std"][k]
        f[f"{k}_evt_vs_base"] = lab_lr(lab_std(y, fs, o, e), base)
        f[f"{k}_evt_vs_night"] = lab_lr(lab_std(y, fs, o, e), nt)
        for i in range(3):
            amp = lab_std(y, fs, o + i * d / 3, o + (i + 1) * d / 3)
            f[f"{k}_third{i + 1}_vs_base"], f[f"{k}_third{i + 1}_vs_night"] = lab_lr(amp, base), lab_lr(amp, nt)
        f[f"{k}_first10_vs_night"] = lab_lr(lab_std(y, fs, o, min(o + 10, e)), nt)
        f[f"{k}_last10_vs_night"] = lab_lr(lab_std(y, fs, max(o, e - 10), e), nt)
        f[f"{k}_late_vs_early"] = lab_lr(lab_std(y, fs, o + d / 2, e), lab_std(y, fs, o, o + d / 2))
        f[f"{k}_rec_vs_evt"] = lab_lr(lab_std(y, fs, e, e + 15), lab_std(y, fs, o, e))
        f[f"{k}_rec_vs_night"] = lab_lr(lab_std(y, fs, e, e + 15), nt)
        env = pd.Series(y).rolling(5 * fs, center=True, min_periods=fs).std().to_numpy()[o * fs:e * fs]
        f[f"{k}_flat_frac"] = float((env < 0.25 * nt).mean()) if len(env) else np.nan
        f[f"{k}_env_min"] = lab_lr(float(np.nanmin(env)) if len(env) else np.nan, nt)
        f[f"{k}_env_max"] = lab_lr(float(np.nanmax(env)) if len(env) else np.nan, nt)
        if len(env) >= 4 * fs:                     # where in the event effort / flow comes back
            act = env > 0.5 * nt
            f[f"{k}_first_active_frac"] = float(np.argmax(act) / len(act)) if act.any() else 1.0
            f[f"{k}_last_flat_frac"] = float(1 - np.argmax(act[::-1]) / len(act)) if act.any() else 1.0
        f[f"{k}_regular_evt"] = lab_regular(lab_seg(y, fs, o, e), fs)
        f[f"{k}_regular_base"] = lab_regular(lab_seg(y, fs, 0, o), fs)
    t, a = L["thorax"][w0 * BELT_FS:w1 * BELT_FS], L["abdomen"][w0 * BELT_FS:w1 * BELT_FS]
    f["corr_base"] = lab_corr(lab_seg(t, BELT_FS, 0, o), lab_seg(a, BELT_FS, 0, o))
    f["corr_evt"] = lab_corr(lab_seg(t, BELT_FS, o, e), lab_seg(a, BELT_FS, o, e))
    for i in range(3):
        f[f"corr_third{i + 1}"] = lab_corr(lab_seg(t, BELT_FS, o + i * d / 3, o + (i + 1) * d / 3),
                                           lab_seg(a, BELT_FS, o + i * d / 3, o + (i + 1) * d / 3))
    f["sum_vs_parts_evt"] = lab_lr(lab_std(L["sum"][w0 * BELT_FS:w1 * BELT_FS], BELT_FS, o, e),
                                   lab_std(t, BELT_FS, o, e) + lab_std(a, BELT_FS, o, e))
    f["effort_vs_flow_evt"] = (f["sum_evt_vs_night"] - f["flow_evt_vs_night"]
                               if np.isfinite(f["flow_evt_vs_night"]) else np.nan)
    for i in range(3):
        f[f"effort_vs_flow_third{i + 1}"] = f[f"sum_third{i + 1}_vs_night"] - f[f"flow_third{i + 1}_vs_night"]
    pos = L["position"][on * BELT_FS:off * BELT_FS]
    f["position"] = float(np.nanmedian(pos)) if np.isfinite(pos).any() else np.nan
    sp = L["spo2"][w0:w1]
    b = np.nanmedian(sp[:o]) if np.isfinite(sp[:o]).any() else np.nan
    has = np.isfinite(sp[o:]).any()
    f["spo2_base"], f["spo2_drop"] = b, (b - np.nanmin(sp[o:])) if has else np.nan
    f["spo2_nadir_after_offset_s"] = float(np.nanargmin(sp[o:]) - d) if has else np.nan
    return f


def lab_window(L) -> np.ndarray:
    """7 x n channels at 10 Hz for the CNN: airflow, thorax, abdomen, sum, flutter (log), snoring (log), SpO2."""
    flow = L["flow"].reshape(-1, 2).mean(1)
    flut = np.log1p(L["flutter"]).reshape(-1, 2).mean(1)
    sp = pd.Series(L["spo2"]).interpolate(limit_direction="both").fillna(95).to_numpy()
    return np.stack([flow, L["thorax"], L["abdomen"], L["sum"], flut, np.log1p(L["snore"]),
                     np.repeat(sp, LAB_FS)]).astype(np.float32)


n_win = (LAB_PRE + LAB_POST) * LAB_FS
lab_rows, lab_win = [], np.zeros((len(apn), 8, n_win), np.float32)
for pid, grp in tqdm(apn.groupby("patient_id"), desc="Section 14: lab features"):
    L = lab_signals(pid)
    W = lab_window(L)
    for i, r in grp.iterrows():
        lab_rows.append({"idx": i, **lab_features(L, int(r.onset_s), int(r.offset_s))})
        a = (r.onset_s - LAB_PRE) * LAB_FS
        lo, hi = max(a, 0), min(a + n_win, W.shape[1])
        lab_win[i, :7, lo - a:hi - a] = W[:, lo:hi]
        base = np.median(W[6, max(0, a):r.onset_s * LAB_FS])
        lab_win[i, 6] = np.where(lab_win[i, 6] != 0, (lab_win[i, 6] - base) / 4, 0)
        lab_win[i, 7, LAB_PRE * LAB_FS:min(n_win, (LAB_PRE + r.offset_s - r.onset_s) * LAB_FS)] = 1.0
lab_win = np.clip(lab_win, -20, 20)
Xl = pd.DataFrame(lab_rows).set_index("idx").sort_index()
LAB_FEATURES = list(Xl.columns)
LAB_BELT_FEATURES = [c for c in LAB_FEATURES if c.startswith(("thorax", "abdomen", "sum", "corr"))] + ["duration_s"]
print(f"{len(LAB_FEATURES)} lab features ({len(LAB_BELT_FEATURES)} belts only), {len(apn)} expert apneas; "
      f"CNN windows {lab_win.shape}")
display(pd.concat([Xl, apn["type"]], axis=1).groupby("type")[
    ["flow_evt_vs_night", "sum_evt_vs_night", "sum_third1_vs_night", "sum_third3_vs_night",
     "sum_first_active_frac", "effort_vs_flow_evt", "corr_evt", "flutter_evt_vs_base"]].median().reindex(CLASSES).T.round(2))


# %%
def lab_gbm(cols) -> np.ndarray:
    """Out-of-fold probabilities (OA, CA, MA) of gradient boosting, averaged over 3 seeds."""
    P = np.zeros((len(apn), 3))
    for k in range(5):
        tr, te = (apn.fold != k).to_numpy(), (apn.fold == k).to_numpy()
        for seed in range(3):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                               class_weight="balanced", random_state=seed).fit(Xl.loc[tr, cols], ya[tr])
            P[te] += m.predict_proba(Xl.loc[te, cols])[:, [list(m.classes_).index(c) for c in CLASSES]] / 3
    return P


class LabBlock(nn.Module):
    def __init__(self, cin, cout, k=7):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(),
                                 nn.Conv1d(cout, cout, k, padding=k // 2), nn.BatchNorm1d(cout))
        self.skip = nn.Conv1d(cin, cout, 1)
        self.post = nn.Sequential(nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.1))

    def forward(self, x):
        return self.post(self.net(x) + self.skip(x))


class LabCNN(nn.Module):
    def __init__(self, cin=8):
        super().__init__()
        self.f = nn.Sequential(LabBlock(cin, 32), LabBlock(32, 48), LabBlock(48, 64), LabBlock(64, 96),
                               LabBlock(96, 128))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 3))

    def forward(self, x):
        h = self.f(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


def lab_cnn_fit(Xtr, ytr, Xva, yva, seed, weight):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = LabCNN().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float32, device=DEVICE))
    Xt, yt, Xv = (torch.tensor(v, device=DEVICE) for v in (Xtr, ytr, Xva))
    best, state, wait = -1.0, None, 0
    for _ in range(60):
        m.train()
        perm = torch.randperm(len(Xt), device=DEVICE)
        for b in range(0, len(perm), 64):
            i = perm[b:b + 64]
            xb = torch.roll(Xt[i], int(np.random.randint(-30, 31)), -1)          # shift up to 3 s
            sc = torch.empty(len(i), 8, 1, device=DEVICE).uniform_(0.8, 1.25)
            sc[:, 7] = 1.0                                                        # never scale the event mask
            opt.zero_grad()
            lossf(m(xb * sc), yt[i]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            pv = m(Xv).argmax(1).cpu().numpy()
        score = (pv == yva).mean() + np.mean([(pv[yva == c] == c).mean() for c in range(3) if (yva == c).any()])
        if score > best:
            best, wait, state = score, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                break
    m.load_state_dict(state)
    m.eval()
    return m


def lab_cnn() -> np.ndarray:
    yi = pd.Series(ya).map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    P = np.zeros((len(apn), 3))
    for k in range(5):
        te = (apn.fold == k).to_numpy()
        inner = [q for q in range(5) if q != k]
        for j, seed in enumerate((0, 1, 2)):
            va = (apn.fold == inner[j]).to_numpy()
            tr = ~te & ~va
            w = np.sqrt(tr.sum() / (3 * np.bincount(yi[tr], minlength=3)))
            m = lab_cnn_fit(lab_win[tr], yi[tr], lab_win[va], yi[va], seed, w)
            with torch.no_grad():
                P[te] += torch.softmax(m(torch.tensor(lab_win[te], device=DEVICE)), 1).cpu().numpy() / 3
            del m
            torch.cuda.empty_cache()
        print(f"  CNN fold {k}: accuracy {(np.array(CLASSES)[P[te].argmax(1)] == ya[te]).mean():.3f}", flush=True)
    return P


lab_proba = {"GBM, all lab features": lab_gbm(LAB_FEATURES), "GBM, belts only": lab_gbm(LAB_BELT_FEATURES)}
if DEEP_RUN:
    lab_proba["CNN, raw lab signals"] = lab_cnn()
    lab_proba["Ensemble: GBM all + CNN"] = (lab_proba["GBM, all lab features"] + lab_proba["CNN, raw lab signals"]) / 2
else:
    print("No GPU: the CNN and the ensemble are skipped (as in section 8.7)")
lab_pred = {"E3 PPG + SpO2": e4_pred["E3 PPG + SpO2"][0], "E4 PPG + SpO2 + belts": e4_pred["E4 PPG + SpO2 + belts"][0],
            **{k: np.array(CLASSES)[v.argmax(1)] for k, v in lab_proba.items()}}


def lab_scores(yy, pr) -> np.ndarray:
    return np.array([(pr == yy).mean(), balanced_accuracy_score(yy, pr), f1_score(yy, pr, labels=CLASSES, average="macro"),
                     (pr[yy == "CA"] == "CA").mean(), (pr[yy == "MA"] == "MA").mean()])


LAB_MEASURES = ("accuracy", "balanced accuracy", "macro-F1", "recall CA", "recall MA")
rng = np.random.default_rng(SEED)
lab_boot = []
for _ in range(1000):
    idx = np.concatenate([pat_rows[p] for p in rng.choice(list(pat_rows), len(pat_rows))])
    if len(np.unique(ya[idx])) < 3:
        continue
    lab_boot.append({k: lab_scores(ya[idx], v[idx]) for k, v in lab_pred.items()})

rows = []
for k, pr in lab_pred.items():
    _, rec, _, _ = precision_recall_fscore_support(ya, pr, labels=CLASSES, zero_division=0)
    v = np.array([b[k] for b in lab_boot])
    per_pat = pd.Series(pr == ya).groupby(apn.patient_id.to_numpy()).mean()
    rows.append({"model": k, "accuracy": (pr == ya).mean(),
                 "accuracy 95% CI": f"{np.percentile(v[:, 0], 2.5):.3f}-{np.percentile(v[:, 0], 97.5):.3f}",
                 "balanced accuracy": balanced_accuracy_score(ya, pr),
                 "balanced accuracy 95% CI": f"{np.percentile(v[:, 1], 2.5):.3f}-{np.percentile(v[:, 1], 97.5):.3f}",
                 "macro-F1": f1_score(ya, pr, labels=CLASSES, average="macro"),
                 "macro-F1 95% CI": f"{np.percentile(v[:, 2], 2.5):.3f}-{np.percentile(v[:, 2], 97.5):.3f}",
                 "recall OA": rec[0], "recall CA": rec[1], "recall MA": rec[2],
                 "patients with accuracy >= 80%": f"{(per_pat >= 0.8).sum()}/{len(per_pat)}"})
lab_table = pd.DataFrame(rows).set_index("model").round(3)
lab_table.to_csv(OUT / "lab_channels_expert_events.csv")
print(f"Always answering obstructive: accuracy {(ya == 'OA').mean():.1%}")
display(lab_table)

lab_conf = pd.concat({k: pd.crosstab(pd.Series(ya, name="expert"), pd.Series(v, name="predicted"))
                      .reindex(index=CLASSES, columns=CLASSES, fill_value=0) for k, v in lab_pred.items()})
lab_conf.to_csv(OUT / "lab_channels_confusion.csv")
display(lab_conf)

lab_pairs = {f"{k} - {ref.split(' ')[0]}": (k, ref) for k in lab_proba for ref in ("E3 PPG + SpO2", "E4 PPG + SpO2 + belts")}
lab_diff = pd.DataFrame({name: {m: f"{np.mean(d[:, i]):+.3f} [{np.percentile(d[:, i], 2.5):+.3f}, "
                                   f"{np.percentile(d[:, i], 97.5):+.3f}]" for i, m in enumerate(LAB_MEASURES)}
                         for name, (a, b) in lab_pairs.items()
                         for d in [np.array([s[a] - s[b] for s in lab_boot])]}).T
lab_diff.to_csv(OUT / "lab_channels_bootstrap.csv")
display(lab_diff)

# %% [markdown]
# ## 15. Notes and limitations
# * Labels are expert-scored on a level-3 PSG without EEG: wake is not removed and arousal-only hypopneas
#   are missing. Estimated indices use hours with signal, not hours of sleep. These are research estimates,
#   not a diagnosis.
# * One patient can dominate a class (check the fold table in section 4); results need confidence intervals
#   over patients and an external test set (MESA or CPS) before any claim.
# * The PPG here is clinical finger transmission PPG at 80 Hz. A ring uses reflectance PPG, and continuous
#   wearable sampling is about 25 Hz (experiment E5).
# * No IMU in OSASUD, so samsung.pdf's motion and body-position inputs could not be tested.
# * **Central-apnea typing.** Two changes, chosen on held-out-patient results of the whole pipeline:
#   Stage 2 is trained on Stage 1's detections instead of expert-marked events, and it has the flatness,
#   persistence and periodicity features (section 6). Each helped on its own; training on detections
#   helped most. Also tried and *not* kept: training on expert and detected events together (worse), and
#   boosting the central and mixed classes after training (more central apneas found, but almost twice as
#   many false central calls and a worse night-level central apnea index).
# * **Plan items M1 and phase thirds (section 8.4).** Random Forest reaches a higher plain accuracy than
#   gradient boosting by answering "obstructive" more often; balanced accuracy is about the same. The phase
#   thirds show the expected pattern on average (mixed apneas regain modulation in the last third, central
#   ones do not), but adding them did not raise mixed-apnea recall. Inside the full pipeline, Random Forest
#   typed fewer central apneas correctly and the thirds slightly lowered macro-F1, so neither is used there.
# * **Signal baselines E1 / E2 (section 8.5).** On expert-marked apneas, both signals together are best
#   (macro-F1 0.514, against 0.462 SpO2 only and 0.492 PPG only), but the patient-bootstrap 95 % intervals
#   of the differences include zero, so with 30 patients PPG's added value is not proven. The two signals
#   do different jobs: central-apnea recall comes from PPG (0.35 PPG only, 0.29 SpO2 only), while SpO2
#   alone finds the most mixed apneas (recall 0.39, against 0.30 with both). Checked in the full pipeline
#   as well (typing trained on detections, Stage 1 and the gate unchanged): the central apnea index tracks
#   the expert with r = 0.70 using both signals, 0.54 PPG only and 0.43 SpO2 only.
# * **E7, obstructive vs central only (section 8.6).** Training without mixed apneas barely helps: balanced
#   accuracy 0.651 against 0.640 for the 3-class model with its mixed option removed (95 % interval of the
#   difference includes zero), and accuracy is 77.9 % against 76.6 % for always answering obstructive. Mixed
#   apneas are not the main problem; obstructive and central are hard to tell apart with these features.
# * **Deep models M3-M6 (section 8.7).** All four type expert-marked apneas worse than the feature model M2
#   (macro-F1 0.43-0.47 against 0.514) and call many more events mixed (368-526 false mixed predictions
#   against 146). The plan's main comparison: the phase-aware M6 does *not* improve mixed-apnea recall over
#   M5 (0.378 against 0.494; 95 % interval of the difference -0.193 to -0.019). It makes fewer false mixed
#   calls (368 against 526; difference -159, interval -295 to -41), so it trades recall for precision;
#   macro-F1 is about the same. The control that is only told where the event is (M5 + event mask) makes the
#   same trade, and M6 does not differ from it on any measure, so the effect comes from knowing the event
#   boundaries, not from the phase structure. Results vary a lot between seeds (M5 mixed recall 0.33-0.57
#   over 5 seeds). A development run of the same design chose different settings for some models; M6 again
#   had lower mixed recall and fewer false mixed calls than M5 there, but the control did better than here.
#   With 405 mixed apneas from 30 patients, these networks have little to learn from.
# * **M7, gradient boosting + M6 (section 8.8).** Averaging M2's and M6's probabilities with equal weights types
#   slightly better than M2 alone (macro-F1 0.524 against 0.514, balanced accuracy 0.506 against 0.498), but the
#   95 % intervals of the differences include zero (macro-F1 +0.008, -0.013 to +0.032), and mixed-apnea recall
#   stays at about 0.3 (0.319 against 0.304). Against M6 alone it is clearly better (macro-F1 +0.067, interval
#   +0.009 to +0.132) with 200 fewer false mixed calls, so the ensemble mostly follows M2. Calibration could not
#   be done reliably: all models are so overconfident on new patients that a uniform guess has a lower log loss
#   (M2 2.87, M6 1.73, uniform 1.10); temperature scaling flattens the probabilities to almost uniform, and Platt
#   scaling helps M2 but makes the deep models worse. A weight chosen on validation patients goes to the deep
#   model (biased, see section 8.8) and types worse (macro-F1 0.468). M2 + M5 does about as well as M7 (0.526).
# * **Optuna tuning (section 8.9).** Each fold was tuned on its own validation patients. This also removes
#   a small leak in section 8.7, whose settings were chosen on the validation F1 averaged over all folds,
#   so test patients of one fold were validation patients of another. Validation F1 rose in every study,
#   but the gains on test patients were small. Tuned M2 types no better (macro-F1 0.506 against 0.514):
#   it finds more mixed apneas (recall 0.385 against 0.304; difference +0.084, interval +0.010 to +0.182)
#   but makes about twice as many false mixed calls (298 against 146). The deep models gain 0.01-0.04
#   (M5 0.475, M6 0.489, control 0.499), and none reaches M2. The best settings differ from fold to fold
#   (learning rate across the whole range, focal loss in 6 of 15 deep studies), so with about 5 validation
#   patients per fold the search mostly follows noise. Main comparison after tuning: M6 now finds as many
#   mixed apneas as M5 (0.351 against 0.319; difference +0.024, interval -0.113 to +0.115) and still makes
#   fewer false mixed calls (300 against 406; difference -105, interval -185 to -37). Against the
#   event-mask control the trade is unchanged: lower mixed recall (difference -0.104, interval -0.182 to
#   0.000) and fewer false mixed calls (-143). So there is still no evidence that the phase structure helps
#   beyond knowing the event boundaries. Seed spread stays large (tuned M5 mixed recall 0.22-0.54 over
#   5 seeds). Tuned M7 (tuned M2 + tuned M6) has the highest macro-F1 so far, 0.533 (balanced accuracy
#   0.519), against 0.524 before tuning. Against tuned M2 the macro-F1 difference is +0.021 (interval
#   -0.032 to +0.078), with 113 fewer false mixed calls.
# * **E5, PPG at 25 Hz (section 10).** Resampling the raw PPG from 80 to 25 Hz (a watch's rate) changes
#   almost nothing in the signal: the same share of clean seconds (median 88.7% per night), the same beats
#   (25/80 Hz ratio 1.000) and a median pulse-rate difference of 0.4 bpm. The same expert events pass the
#   quality checks (1,814 OA, 553 CA, 405 MA). Typing these apneas is unchanged: balanced accuracy 0.499
#   against 0.498 (difference +0.001, interval -0.013 to +0.012), macro-F1 0.513 against 0.514; central
#   recall is a little higher (+0.034, interval 0.000 to +0.071) and mixed recall a little lower (-0.022,
#   interval -0.055 to +0.003). Detection is unchanged (AUROC 0.810, event F1 0.615 against 0.613). In the
#   whole pipeline, though, Stage 2 marks more detections as indeterminate at 25 Hz: variant C types 68%
#   of the detected apneas instead of 79%, with macro-F1 on typed 0.510 against 0.526 and 77 central
#   apneas typed central instead of 110. The night indices are as good or slightly better (AHI r 0.85,
#   central apnea index r 0.74 against 0.69, no false CAI >= 5/h). This pipeline comparison is a single run
#   without intervals; the paired event-level comparison above shows no loss, so 25 Hz looks sufficient,
#   but the indeterminate thresholds should be checked again on watch data.
# * **E4, effort belts as an upper bound (section 11).** Adding the thoracic and abdominal belts to E3 raises
#   balanced accuracy from 0.498 to 0.662 (difference +0.166, interval +0.082 to +0.270) and macro-F1 from 0.514
#   to 0.663; accuracy is 78.0 % (E3: 67.0 %). Almost all of the gain is in central apneas: recall 0.73 against
#   0.34 (+0.390, interval +0.197 to +0.562), and only 92 central apneas are called obstructive instead of 308.
#   Mixed apneas gain little (recall 0.37 against 0.30; +0.071, interval -0.048 to +0.259): even with the belts,
#   146 of 405 are called obstructive and 110 central. The belts alone type about as well as E4 (balanced
#   accuracy 0.658). So most of the central-apnea error comes from PPG and SpO2 seeing breathing effort only
#   indirectly, while mixed apneas stay hard even with a direct effort signal, at least with these
#   event-level features. The bound is optimistic: the scorers used these belts to label the events.
# * **Remaining plan items (section 12).** *Pulse-rate variability and pulse shape* (9 features) do not help:
#   balanced accuracy 0.496 against 0.498 (difference -0.002, interval -0.018 to +0.009); central recall
#   +0.016 (interval -0.006 to +0.035) and mixed recall slightly lower (-0.033, interval -0.072 to -0.008).
#   All three types show lower beat-to-beat variability during the event, so these features carry little
#   type information. *Patient balancing* does not help either: full weighting -0.010 (interval -0.027 to
#   +0.009), square-root weighting -0.007 (interval -0.026 to +0.007), both with slightly lower mixed recall;
#   the few patients with many central or mixed apneas seem to carry real information rather than only
#   bias. *Coverage per type:* E3 types 83% of obstructive but only 69% of central and 69% of mixed apneas,
#   so the model does withhold central and mixed events more often, as the plan feared. *Variation across
#   patients:* among patients with at least 5 events of a type, median recall is 0.88 for obstructive
#   (25 patients, 0.59-1.00), 0.24 for central (12 patients, 0-0.63, one at 0) and 0.13 for mixed
#   (9 patients, 0-0.69, two at 0). M6 against M5 on mixed recall per patient (9 patients): with the
#   section 8.7 settings M6 is better in 1, worse in 5 and equal in 3 (median -0.10, range -0.24 to +0.02);
#   with the Optuna settings better in 2, worse in 3 and equal in 4 (median 0.00, range -0.24 to +0.16).
#   M6 makes fewer false mixed calls in most patients. So the phase-aware model gives no consistent gain
#   in mixed-apnea recognition across patients.
# * **Further samsung.pdf checks (section 13).** *Whole-night ODI3 as an input* does not help and slightly hurts:
#   balanced accuracy 0.477 against 0.498 (difference -0.021, interval -0.049 to +0.003), macro-F1 -0.025
#   (interval -0.064 to -0.001). A night-level value is the same for all events of a patient, so with 30
#   patients it mostly tells the model which patient an event comes from. *UCD, SpO2 only:* trained and tested
#   on UCD (5 subject folds) the core SpO2 set reaches balanced accuracy 0.459 (interval 0.353 to 0.518), about
#   as in OSASUD with SpO2 only (E1: 0.464; core set alone 0.397, so OSASUD's periodicity features matter).
#   Trained on OSASUD and tested on UCD it does not transfer: balanced accuracy 0.366 (0.345 to 0.397), barely
#   above chance (0.333), accuracy 36.4 % where always answering central would give 49.8 %; 274 of 341 central
#   apneas are called obstructive. The two cohorts differ (stroke unit against a sleep clinic, mostly central
#   against mostly obstructive apneas, different oximeters), so SpO2-based typing learned on OSASUD should not be
#   expected to carry over without retraining. *Simulated apnoea (neck PPG, healthy adults):* the PPG-baseline
#   breathing signal gives the breathing rate well in normal breathing (median error 0.23 breaths/min, 67 % within
#   2/min), the amplitude and interval signals much less so (3.4-4.3/min). During a voluntary breath hold the
#   baseline signal's modulation drops in 73 % of holds against 49 % of normal-breathing trials over the same
#   seconds (AUROC 0.71, interval 0.62 to 0.80); amplitude and interval signals separate less (AUROC 0.55-0.63).
#   The finger-PPG beat settings count about two beats per heartbeat on the neck PPG (heart rate off by a median
#   12.6 bpm, 1.7 bpm with the adapted settings), but the breathing results hardly change with the adapted settings.
#   So the PPG does carry the breathing rhythm, but whether it stops is detected only weakly, in line with
#   samsung.pdf's warning that this cue "isn't sufficiently reliable by itself". These are healthy awake adults
#   with a neck sensor, not sleeping patients with a finger sensor.
# * **Lab channels (section 14, not a wearable model).** With airflow, both belts, snoring, position and SpO2 (no PPG),
#   typing goes well above 80 %. The 1-D CNN on the raw signals reaches accuracy 87.7 % (95 % interval 84.8-91.5 %),
#   balanced accuracy 0.829 and macro-F1 0.822, with recall 0.92 obstructive, 0.84 central and 0.72 mixed; 26 of 30
#   patients are typed at least 80 % correctly. Against E3 (PPG + SpO2, 67.0 %) that is +0.209 accuracy (interval
#   +0.138 to +0.281); against E4 (78.0 %) +0.097 (+0.049 to +0.141), and mixed recall rises by +0.349 (+0.204 to
#   +0.461). Gradient boosting on 105 lab features reaches 83.4 % (belts only 83.2 %, so the new belt features alone
#   beat E4 by +0.052, interval +0.028 to +0.074: comparing each third of the event with the night and timing when
#   effort returns is what finds mixed apneas). The ensemble of the two (85.7 %) does not beat the CNN alone. These
#   channels are the ones the scorers used to label the events, so this is an upper bound for OSASUD, and like the
#   other typing results it starts from expert-marked apneas. It shows that the types are learnable from 30 patients
#   once breathing effort and airflow are measured directly; the wearable gap (67 % against 88 %) is a signal problem,
#   not a model problem.
# * The periodicity features describe the 10 minutes around an event, so they partly describe the night
#   rather than the single event. Most central apneas come from a few patients with periodic breathing;
#   with 24 patients having any central apnea, this needs an external test set to confirm.
