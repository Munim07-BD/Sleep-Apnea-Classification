"""Step 2: PPG processing per patient (plan Phase 2; PPGDR from Massie et al. 2023).

For every gap-free PPG stretch (>= MIN_RUN_S), at 80 Hz and again after resampling to 25 Hz (E5):
  1. pulse band 0.5-8 Hz (zero-phase); low-pass copy for baseline; 0.15 Hz high-pass copy for PPGDR
  2. pulse peaks (min distance 0.33 s, prominence relative to the local 5 s std) and the trough before each
  3. surrogates: baseline wander, pulse amplitude, pulse interval
  4. interpolated to 4 Hz and band-passed 0.1-0.5 Hz
  5. normalised per patient with median/IQR of the whole night (no labels used)
  + PPGDR: peak envelope of the high-passed PPG at 4 Hz, minus 6 s moving mean, / 30 s moving IQR
  + PPG pulse rate and raw pulse amplitude at 1 Hz (replacement for the monitor HR, leakage rule)
Per-second QC flags: PPG missing, flat, clipped; SpO2 outside 50-100 % set to NaN.

Output: data/interim/ppg/pNN.npz
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

from common import (BASELINE_LOWPASS, CONTINUOUS, MASSIE_IRREGULAR_REL, MIN_RUN_S, PPG_DIR, PPG_RAILS,
                    PPGDR_HIGHPASS, PPGDR_IQR_S, PPGDR_MA_S, PULSE_BAND, QC_PULSE_INTERVAL_S, QC_SPO2_VALID,
                    RESP_BAND, SURR_FS, WEARABLE_FS, patient_files, true_segments)

_SOS = {}


def sos(kind: str, fc, fs: int, order: int):
    k = (kind, fc if np.isscalar(fc) else tuple(fc), fs, order)
    if k not in _SOS:
        _SOS[k] = butter(order, fc, btype=kind, fs=fs, output="sos")
    return _SOS[k]


def detect_beats(x: np.ndarray, fs: int, t0: float) -> dict:
    """Pulse peaks/troughs and per-beat values for one gap-free raw PPG stretch starting at t0 seconds."""
    bp = sosfiltfilt(sos("bandpass", PULSE_BAND, fs, 3), x)
    lp = sosfiltfilt(sos("lowpass", BASELINE_LOWPASS, fs, 2), x)
    hp = sosfiltfilt(sos("highpass", PPGDR_HIGHPASS, fs, 2), x)
    local_std = pd.Series(bp).rolling(5 * fs, center=True, min_periods=fs).std().bfill().ffill().to_numpy()
    peaks, _ = find_peaks(bp, distance=max(1, int(QC_PULSE_INTERVAL_S[0] * fs)), prominence=0.6 * local_std)
    if len(peaks) < 3:
        return {}
    prev = np.r_[max(0, peaks[0] - fs), peaks[:-1]]
    troughs = np.array([a + int(np.argmin(bp[a:b])) if b > a else b for a, b in zip(prev, peaks)])
    pp = np.r_[np.nan, np.diff(peaks) / fs]
    mean_adj = (pp[1:] + pp[:-1]) / 2
    irregular = np.r_[False, np.abs(np.diff(pp)) > MASSIE_IRREGULAR_REL * mean_adj]
    irregular[np.isnan(np.r_[np.nan, np.diff(pp)])] = False
    implausible = (pp < QC_PULSE_INTERVAL_S[0]) | (pp > QC_PULSE_INTERVAL_S[1])
    return {"t": t0 + peaks / fs, "amp": bp[peaks] - bp[troughs], "pp": pp, "baseline": lp[peaks],
            "envelope": hp[peaks], "implausible": implausible, "irregular": irregular}


def to_grid(bt: np.ndarray, bv: np.ndarray, grid_t: np.ndarray) -> np.ndarray:
    ok = np.isfinite(bv)
    if ok.sum() < 2:
        return np.full(len(grid_t), np.nan)
    return np.interp(grid_t, bt[ok], bv[ok], left=np.nan, right=np.nan)


def bandpass_resp(y: np.ndarray) -> np.ndarray:
    out = np.full_like(y, np.nan)
    for s, e in true_segments(np.isfinite(y), min_len=MIN_RUN_S * SURR_FS):
        out[s:e] = sosfiltfilt(sos("bandpass", RESP_BAND, SURR_FS, 2), y[s:e])
    return out


def ppgdr(env: np.ndarray) -> np.ndarray:
    """Massie et al.: envelope minus 6 s moving average, divided by 30 s moving IQR."""
    s = pd.Series(env)
    ma = s.rolling(PPGDR_MA_S * SURR_FS, center=True, min_periods=SURR_FS).mean()
    r = s.rolling(PPGDR_IQR_S * SURR_FS, center=True, min_periods=PPGDR_IQR_S * SURR_FS // 2)
    iqr = (r.quantile(0.75) - r.quantile(0.25)).replace(0, np.nan)
    return ((s - ma) / iqr).to_numpy()


def process_version(raw: np.ndarray, fs: int, runs_s: list, n_sec: int) -> dict:
    """Run beat detection + surrogates for one sampling rate. raw is the full-night PPG at fs."""
    grid_n = n_sec * SURR_FS
    grid_t = np.arange(grid_n) / SURR_FS
    surr = {k: np.full(grid_n, np.nan) for k in ("bw", "amp", "ibi", "env")}
    beats = {k: [] for k in ("t", "amp", "pp", "implausible", "irregular")}
    for s, e in runs_s:
        b = detect_beats(raw[s * fs:e * fs].astype(np.float64), fs, float(s))
        if not b:
            continue
        g = slice(s * SURR_FS, e * SURR_FS)
        pp_ok = np.where(b["implausible"], np.nan, b["pp"])
        surr["bw"][g] = to_grid(b["t"], b["baseline"], grid_t[g])
        surr["amp"][g] = to_grid(b["t"], b["amp"], grid_t[g])
        surr["ibi"][g] = to_grid(b["t"], pp_ok, grid_t[g])
        surr["env"][g] = to_grid(b["t"], b["envelope"], grid_t[g])
        for k in beats:
            beats[k].append(b[k])
    out = {}
    for k in ("bw", "amp", "ibi"):
        y = bandpass_resp(surr[k])
        med, q1, q3 = np.nanmedian(y), np.nanpercentile(y, 25), np.nanpercentile(y, 75)
        out[k] = ((y - med) / (q3 - q1 if q3 > q1 else 1.0)).astype(np.float32)
        out[f"{k}_norm_median_iqr"] = np.array([med, q3 - q1], np.float64)
    out["ppgdr"] = ppgdr(surr["env"]).astype(np.float32)
    bt = {k: (np.concatenate(v) if v else np.empty(0)) for k, v in beats.items()}
    out.update({f"beat_{k}": v.astype(np.float64 if k == "t" else (bool if k in ("implausible", "irregular")
                                                                   else np.float32)) for k, v in bt.items()})
    # 1 Hz PPG pulse rate and raw pulse amplitude (not band-passed), for cardiovascular features
    sec_t = np.arange(n_sec) + 0.5
    pp_ok = np.where(bt["implausible"], np.nan, bt["pp"]) if len(bt["t"]) else np.empty(0)
    pr = 60.0 / to_grid(bt["t"], pp_ok, sec_t) if len(bt["t"]) else np.full(n_sec, np.nan)
    amp1 = to_grid(bt["t"], bt["amp"], sec_t) if len(bt["t"]) else np.full(n_sec, np.nan)
    covered = np.zeros(n_sec, bool)
    for s, e in runs_s:
        covered[s:e] = True
    out["pulse_rate_1hz"] = np.where(covered, pr, np.nan).astype(np.float32)
    out["pulse_amp_1hz"] = np.where(covered, amp1, np.nan).astype(np.float32)
    return out


def main() -> None:
    if PPG_DIR.exists():
        shutil.rmtree(PPG_DIR)
    PPG_DIR.mkdir(parents=True)
    for f in patient_files(CONTINUOUS):
        z = np.load(f)
        name = str(z["patient"])
        n = len(z["event"])
        x = z["pleth"]
        xs = x.reshape(n, 80)
        missing_s = np.isnan(xs).mean(axis=1) > 0.5
        rng = np.nanmax(xs, axis=1, initial=-np.inf) - np.nanmin(xs, axis=1, initial=np.inf)
        flat_s = ~missing_s & (rng <= 2)
        clipped_s = ~missing_s & (np.isin(xs, PPG_RAILS).mean(axis=1) >= 0.25)
        full_s = ~np.isnan(xs).any(axis=1)
        runs_s = true_segments(full_s & ~flat_s, min_len=MIN_RUN_S)

        out = {"patient": np.asarray(name), "surr_fs": np.int32(SURR_FS),
               "qc_ppg_missing_s": missing_s, "qc_ppg_flat_s": flat_s, "qc_ppg_clipped_s": clipped_s}
        spo2 = z["spo2"].copy()
        spo2[(spo2 < QC_SPO2_VALID[0]) | (spo2 > QC_SPO2_VALID[1])] = np.nan
        out["spo2_clean"] = spo2

        v80 = process_version(x, 80, runs_s, n)
        x25 = np.full(n * WEARABLE_FS, np.nan, np.float32)
        for s, e in runs_s:
            x25[s * WEARABLE_FS:e * WEARABLE_FS] = resample_poly(x[s * 80:e * 80].astype(np.float64), 5, 16)
        v25 = process_version(x25, WEARABLE_FS, runs_s, n)
        out["pleth_25"] = x25
        out.update({f"{k}_80": v for k, v in v80.items()})
        out.update({f"{k}_25": v for k, v in v25.items()})
        np.savez_compressed(PPG_DIR / f"{name}.npz", **out)
        nb = len(v80["beat_t"])
        print(f"  {name}: {len(runs_s)} PPG stretches, {nb} beats @80 Hz "
              f"({v80['beat_implausible'].mean():.1%} implausible), {len(v25['beat_t'])} beats @25 Hz")


if __name__ == "__main__":
    main()
