"""Categorize and extract the additional sources:

  - "respiratory and pulse oximetry waveforms from healthy adults during simulated apnoeaevents"
        -> extracted_data/simulated_apnoea/
  - "challenge-2018-1.0.0" (PhysioNet/CinC Challenge 2018; 9 unlabeled test PSGs)
        -> extracted_data/challenge2018/
  - "little files" (MESA data dictionary, chatppg dataset index / leaderboard)
        -> extracted_data/reference/

Usage (from the project root):
    python scripts/extract_extra_datasets.py
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "extracted_data"
SIM_DIR = ROOT / "respiratory and pulse oximetry waveforms from healthy adults during simulated apnoeaevents"
CH_DIR = ROOT / "challenge-2018-1.0.0"
LITTLE = ROOT / "little files"

# ------------------------------------------------------- simulated apnoea ---
PPG_FS = 250  # Hz, from the dataset's Plotting_Code.m
# Column -> output key. PDn = 660 nm (red), PDn_9 = 940 nm (infrared), per Plotting_Code.m titles.
PPG_COLS = {f"PD{i}": f"ppg_red_pd{i}" for i in range(1, 5)} | {f"PD{i}_9": f"ppg_ir_pd{i}" for i in range(1, 5)}
TRIAL_RE = re.compile(r"Subject(\d+)_(\d+)cmH2O_(normal|apnea)(\d)?")


def valid_inline(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows up to the first non-increasing timestamp (the rest of each file is padding)."""
    t = df.iloc[:, 0].to_numpy()
    bad = np.flatnonzero(np.diff(t) <= 0)
    return df.iloc[: bad[0] + 1] if len(bad) else df


def estimate_breath_hold(t: np.ndarray, dp: np.ndarray, win_s: float = 1.0, min_len_s: float = 5.0):
    """Estimate the breath-hold as the longest stretch where inspiratory differential pressure is flat.

    Rolling std over 1 s on a 10 Hz grid; 'flat' = std below 15 % of the trial's 75th-percentile std.
    Returns (start_s, end_s, threshold) or (nan, nan, threshold) if no flat stretch >= min_len_s.
    """
    grid = np.arange(t[0] + win_s / 2, t[-1] - win_s / 2, 0.1)
    idx = np.searchsorted(t, grid)
    half = int(round(win_s / 2 / np.median(np.diff(t))))
    stds = np.array([dp[max(0, i - half): i + half].std() for i in idx])
    thr = 0.15 * np.percentile(stds, 75)
    flat = stds < thr
    best, cur_start = (np.nan, np.nan), None
    for k, f in enumerate(np.r_[flat, False]):
        if f and cur_start is None:
            cur_start = k
        elif not f and cur_start is not None:
            s, e = grid[cur_start], grid[k - 1]
            if e - s >= min_len_s and (np.isnan(best[0]) or e - s > best[1] - best[0]):
                best = (s, e)
            cur_start = None
    return float(best[0]), float(best[1]), float(thr)


def process_simulated() -> None:
    out = OUT / "simulated_apnoea"
    if out.exists():
        shutil.rmtree(out)
    (out / "baseline").mkdir(parents=True)

    demo = pd.read_csv(SIM_DIR / "Demographic_Data.csv", encoding="utf-8-sig")
    demo = demo.loc[:, ~demo.columns.str.startswith("Unnamed")]
    demo.columns = [c.strip() for c in demo.columns]
    demo = demo[pd.to_numeric(demo["Subject Number"], errors="coerce").notna()]
    demo["Subject Number"] = demo["Subject Number"].astype(int)
    demo.to_csv(out / "subjects.csv", index=False)

    rows = []
    for inline_f in sorted((SIM_DIR / "Inline_PQ_Data").glob("Subject*/*.csv")):
        m = TRIAL_RE.match(inline_f.stem)
        subj, cmh2o, cond, rep = int(m[1]), int(m[2]), m[3], m[4]
        pulse_f = SIM_DIR / "Neck_Pulse_Oximeter_Data" / f"Subject{subj}" / f"{inline_f.stem}_pulse.csv"
        pq = valid_inline(pd.read_csv(inline_f))
        t_pq = pq.iloc[:, 0].to_numpy(np.float64)
        gauge = pq.iloc[:, 1].to_numpy(np.float32)
        dp = pq.iloc[:, 2].to_numpy(np.float32)
        payload = {"pq_time_s": t_pq, "gauge_pressure_cmH2O": gauge, "diff_pressure_cmH2O": dp,
                   "subject": np.asarray(subj), "cpap_cmH2O": np.asarray(cmh2o), "condition": np.asarray(cond)}
        ppg_dur = np.nan
        if pulse_f.exists():
            pp = pd.read_csv(pulse_f)
            payload["ppg_time_s"] = pp.iloc[:, 0].to_numpy(np.float64)
            for col, key in PPG_COLS.items():
                payload[key] = pp[col].to_numpy(np.float32)  # raw photodiode volts, as recorded (not inverted)
            payload["ppg_fs"] = np.int32(PPG_FS)
            ppg_dur = float(payload["ppg_time_s"][-1])
        est = (np.nan, np.nan, np.nan)
        if cond == "apnea":
            est = estimate_breath_hold(t_pq, dp)
            payload["est_apnea_start_s"], payload["est_apnea_end_s"] = np.float64(est[0]), np.float64(est[1])
        folder = "simulated_apnea" if cond == "apnea" else "normal_breathing"
        name = f"S{subj:02d}_{cmh2o}cmH2O_{cond}{rep or ''}"
        rel = Path("trials") / folder / f"{name}.npz"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / rel, **payload)
        rows.append({
            "trial": name, "subject": subj, "cpap_cmH2O": cmh2o, "condition": cond, "repeat": int(rep) if rep else 1,
            "category_folder": folder, "inline_samples_valid": len(pq), "inline_duration_s": round(t_pq[-1], 3),
            "inline_fs_approx": round(len(pq) / t_pq[-1], 1), "ppg_duration_s": ppg_dur,
            "est_apnea_start_s": round(est[0], 1) if np.isfinite(est[0]) else np.nan,
            "est_apnea_end_s": round(est[1], 1) if np.isfinite(est[1]) else np.nan,
            "est_apnea_duration_s": round(est[1] - est[0], 1) if np.isfinite(est[0]) else np.nan,
            "npz_file": rel.as_posix(),
        })
        print(f"simulated {name}: inline {t_pq[-1]:.1f}s, ppg {ppg_dur:.1f}s, est hold {est[0]:.1f}-{est[1]:.1f}s")

    for bf in sorted((SIM_DIR / "Neck_Pulse_Oximeter_Data").glob("Subject*/*_Baseline.csv")):
        subj = int(re.match(r"Subject(\d+)", bf.stem)[1])
        pp = pd.read_csv(bf)
        np.savez_compressed(out / "baseline" / f"S{subj:02d}_baseline.npz",
                            ppg_time_s=pp.iloc[:, 0].to_numpy(np.float64), ppg_fs=np.int32(PPG_FS),
                            **{key: pp[col].to_numpy(np.float32) for col, key in PPG_COLS.items()})
    trials = pd.DataFrame(rows).sort_values(["subject", "cpap_cmH2O", "condition", "repeat"])
    trials.to_csv(out / "trials.csv", index=False)
    for folder, sub in trials.groupby("category_folder"):
        sub.to_csv(out / "trials" / folder / "_index.csv", index=False)


# -------------------------------------------------------- challenge 2018 ---
CH_CHANNELS = ["SaO2", "ABD", "CHEST", "AIRFLOW", "ECG"]  # EEG/EOG/EMG dropped (not wearable, not effort)


def process_challenge() -> None:
    out = OUT / "challenge2018"
    if out.exists():
        shutil.rmtree(out)
    (out / "unlabeled_recordings").mkdir(parents=True)
    agesex = pd.read_csv(CH_DIR / "age-sex.csv")
    rows = []
    for hea in sorted((CH_DIR / "test").glob("*/*.hea")):
        rec = hea.stem
        hd = wfdb.rdheader(str(hea.with_suffix("")))
        mat = hea.with_suffix(".mat")
        if not mat.exists() or mat.stat().st_size != 24 + hd.sig_len * hd.n_sig * 2:
            print(f"challenge {rec}: SKIPPED, .mat incomplete (still downloading?) - re-run later")
            continue
        r = wfdb.rdrecord(str(hea.with_suffix("")), channel_names=CH_CHANNELS)
        payload = {n: r.p_signal[:, i].astype(np.float32) for i, n in enumerate(r.sig_name)}
        payload.update(fs=np.int32(r.fs), record=np.asarray(rec), units=np.asarray(r.units))
        np.savez_compressed(out / "unlabeled_recordings" / f"{rec}.npz", **payload)
        s = payload["SaO2"]
        rows.append({"record": rec, "split": "test", "has_event_labels": False, "fs_hz": r.fs,
                     "hours": round(r.sig_len / r.fs / 3600, 2), "channels": ";".join(r.sig_name),
                     "units": ";".join(r.units),
                     "sao2_valid_frac": round(float(np.mean((s >= 50) & (s <= 100))), 4),
                     "sao2_median": round(float(np.nanmedian(s)), 1)})
        print(f"challenge {rec}: {rows[-1]['hours']} h")
    recs = pd.DataFrame(rows).merge(agesex, left_on="record", right_on="Record", how="left").drop(columns="Record")
    recs.to_csv(out / "records.csv", index=False)


# ------------------------------------------------------------- reference ---
MESA_FOLDER_KEYS = ["Sleep Disordered Breathing", "Apnea-Hypopnea", "Oxygen Saturation", "Sigal Quality",
                    "Signal Quality", "Cardiac Data Within Sleep", "Heart Rate Variability", "Arousals"]
SLEEP_WORDS = ["apnea", "apnoea", "sleep", "spo2", "sao2", "oximet", "psg", "polysomno", "osa"]


def _focus(text: str) -> str:
    t = text.lower()
    for k in ("central", "obstructive", "mixed", "hypopnea"):
        if k in t:
            return k
    return ""


def process_reference() -> None:
    out = OUT / "reference"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    v = pd.read_csv(LITTLE / "mesa-data-dictionary-0.8.0-variables.csv")
    keep = v["folder"].fillna("").apply(lambda f: any(k in f for k in MESA_FOLDER_KEYS))
    mv = v[keep].copy()
    mv.insert(0, "event_type_focus", (mv["display_name"].fillna("") + " " + mv["description"].fillna("")).map(_focus))
    mv.to_csv(out / "mesa_variables_apnea_oxygen_hrv.csv", index=False)
    v.to_csv(out / "mesa_variables_all.csv", index=False)
    pd.read_csv(LITTLE / "mesa-data-dictionary-0.8.0-domains.csv").to_csv(out / "mesa_domains.csv", index=False)
    pd.read_csv(LITTLE / "mesa-data-dictionary-0.8.0-forms.csv").to_csv(out / "mesa_forms.csv", index=False)

    c = pd.read_csv(LITTLE / "chatppg-ppg-dataset-index.csv")
    blob = (c["name"].fillna("") + " " + c["tagline"].fillna("") + " " + c["signals"].fillna("")).str.lower()
    sig = c["signals"].fillna("").str.lower()
    c["has_ppg"] = sig.str.contains("ppg")
    c["has_spo2"] = sig.str.contains("spo2|sao2")
    c["has_resp_or_effort"] = sig.str.contains("resp|effort|thorax|abdom|airflow|flow")
    c["mentions_apnea"] = blob.str.contains("apnea|apnoea|osa\\b")
    c["sleep_related"] = blob.apply(lambda b: any(w in b for w in SLEEP_WORDS))
    rel = c[c["sleep_related"]].sort_values(["mentions_apnea", "has_ppg", "has_spo2"], ascending=False)
    rel.to_csv(out / "ppg_datasets_sleep_related.csv", index=False)
    rel[rel["has_ppg"] & rel["mentions_apnea"]].to_csv(out / "ppg_datasets_with_ppg_and_apnea.csv", index=False)

    lb = pd.read_csv(LITTLE / "chatppg-leaderboard-snapshot.csv")
    lb[lb["task"].str.startswith("sleep-apnea")].to_csv(out / "leaderboard_sleep_apnea.csv", index=False)
    print(f"reference: {len(mv)} MESA vars, {len(rel)} sleep-related PPG datasets")


if __name__ == "__main__":
    process_simulated()
    process_challenge()
    process_reference()
    print("Done ->", OUT)
