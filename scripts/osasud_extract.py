"""Categorize and extract the OSASUD dataset (dataset_OSAS.pickle).

Stage 1 (slow, ~5 min): safely load the pickle and write one continuous file per patient
                        -> extracted_data/osasud/continuous/pNN.npz
Stage 2 (fast):         turn the per-second labels into events, cut event windows into
                        type folders, and write the summary tables.

Usage (from the project root):
    python scripts/osasud_extract.py               # both stages
    python scripts/osasud_extract.py --skip-convert  # stage 2 only (reuse continuous files)
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safe_pickle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PICKLE = ROOT / "dataset_OSAS.pickle"
OUT = ROOT / "extracted_data" / "osasud"
CONT = OUT / "continuous"

PRE_S, POST_S = 30, 60  # context before onset / after event end (project plan: 30-60 s)

# pickle column -> (key in output files, samples per second, role in the project plan, section 4.2)
CHANNELS = {
    "signal_pleth": ("pleth", 80, "wearable: PPG waveform"),
    "SpO2(%)": ("spo2", 1, "wearable: oxygen saturation"),
    "HR(bpm)": ("hr", 1, "wearable: heart rate"),
    "PI(%)": ("pi", 1, "wearable: perfusion index"),
    "PSG_Thorax": ("thorax", 10, "effort reference only (E4)"),
    "PSG_Abdomen": ("abdomen", 10, "effort reference only (E4)"),
    "PSG_Flow": ("flow", 20, "excluded from wearable model: nasal airflow"),
    "PSG_Snore": ("snore", 10, "excluded from wearable model: snoring"),
    "PSG_Position": ("position", 10, "excluded from wearable model: PSG body position"),
    "RR(rpm)": ("rr", 1, "excluded from wearable model: monitor resp. rate (thoracic impedance)"),
    "PVCs(/min)": ("pvcs", 1, "excluded from wearable model: ECG-derived"),
    "signal_ecg_i": ("ecg_i", 80, "excluded from wearable model: ECG"),
    "signal_ecg_ii": ("ecg_ii", 80, "excluded from wearable model: ECG"),
    "signal_ecg_iii": ("ecg_iii", 80, "excluded from wearable model: ECG"),
}
EVENT_CODES = {"NONE": 0, "HYPOPNEA": 1, "APNEA-OBSTRUCTIVE": 2, "APNEA-CENTRAL": 3, "APNEA-MIXED": 4}
CODE_INFO = {  # code -> (raw label, class, output folder)
    1: ("HYPOPNEA", "H", "hypopnea/untyped"),
    2: ("APNEA-OBSTRUCTIVE", "OA", "apnea/obstructive"),
    3: ("APNEA-CENTRAL", "CA", "apnea/central"),
    4: ("APNEA-MIXED", "MA", "apnea/mixed"),
}


def _stack(series: pd.Series, n: int) -> tuple[np.ndarray, int]:
    """Stack per-second arrays (length n) into a flat float32 vector; bad rows become NaN."""
    out = np.full((len(series), n), np.nan, dtype=np.float32)
    bad = 0
    for i, v in enumerate(series.values):
        a = np.asarray(v, dtype=np.float32).ravel() if v is not None else np.empty(0)
        if a.size == n:
            out[i] = a
        elif a.size not in (0, 1):  # scalar NaN = missing, anything else is a malformed row
            bad += 1
            out[i, : min(n, a.size)] = a[:n]
    return out.ravel(), bad


# ------------------------------------------------------------- stage 1 ----
def convert() -> None:
    print("Loading pickle (whitelisted unpickler, takes a few minutes)...")
    df = safe_pickle.load(PICKLE)
    if CONT.exists():
        shutil.rmtree(CONT)
    CONT.mkdir(parents=True)
    for pid in sorted(df["patient"].unique(), key=int):
        sub = df[df["patient"] == pid].sort_values("timestamp_datetime")
        n_dup = int(sub["timestamp_datetime"].duplicated().sum())
        sub = sub.drop_duplicates("timestamp_datetime")
        t = sub["timestamp_datetime"].values.astype("datetime64[s]")
        # Place rows on a complete 1 s grid so gaps become NaN instead of silently joining
        grid = np.arange(t[0], t[-1] + np.timedelta64(1, "s"), np.timedelta64(1, "s"))
        pos = ((t - t[0]) // np.timedelta64(1, "s")).astype(np.int64)
        n = len(grid)
        payload = {
            "start_time": np.asarray(str(t[0])), "patient": np.asarray(f"p{int(pid):02d}"),
            "present": np.zeros(n, bool), "event": np.full(n, -1, np.int8),
        }
        payload["present"][pos] = True
        payload["event"][pos] = sub["event"].map(EVENT_CODES).values.astype(np.int8)
        bad_total = 0
        for col, (key, fs, _) in CHANNELS.items():
            x = np.full(n * fs, np.nan, np.float32)
            if fs == 1:
                vals = sub[col].astype("float32").values
                x[pos] = vals
            else:
                vals, bad = _stack(sub[col], fs)
                bad_total += bad
                idx = (pos[:, None] * fs + np.arange(fs)).ravel()
                x[idx] = vals
            payload[key] = x
            payload[f"{key}_fs"] = np.int32(fs)
        np.savez_compressed(CONT / f"p{int(pid):02d}.npz", **payload)
        print(f"  p{int(pid):02d}: {len(sub)} s of data, {n - len(sub)} missing s, "
              f"{n_dup} duplicate timestamps, {bad_total} malformed rows")
    del df


# ------------------------------------------------------------- stage 2 ----
def runs(codes: np.ndarray):
    """Yield (start, end_exclusive, code) for contiguous runs of the same event code."""
    change = np.flatnonzero(np.diff(codes)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(codes)]
    for s, e in zip(starts, ends):
        yield int(s), int(e), int(codes[s])


def extract_events() -> None:
    ev_dir = OUT / "events"
    if ev_dir.exists():
        shutil.rmtree(ev_dir)
    keys = [v[0] for v in CHANNELS.values()]
    ev_rows, pat_rows = [], []
    for f in sorted(CONT.glob("p*.npz")):
        z = np.load(f)
        pid = str(z["patient"])
        start = pd.Timestamp(str(z["start_time"]))
        codes = z["event"]
        n = len(codes)
        sig = {k: (z[k], int(z[f"{k}_fs"])) for k in keys}
        pleth = sig["pleth"][0].reshape(n, 80)
        spo2 = sig["spo2"][0]
        k = 0
        for s, e, c in runs(codes):
            if c <= 0:
                continue
            raw, cls, folder = CODE_INFO[c]
            eid = f"{pid}_e{k:04d}"
            k += 1
            w0, w1 = max(0, s - PRE_S), min(n, e + POST_S)
            payload = {key: x[w0 * fs:w1 * fs] for key, (x, fs) in sig.items()}
            payload.update({f"{key}_fs": np.int32(fs) for key, (_, fs) in sig.items()})
            payload["event_per_second"] = codes[w0:w1]
            # QC (plan step 2): missing / flat PPG, SpO2 missing or outside 50-100 %
            ev_pl = pleth[s:e]
            ev_sp = spo2[s:e]
            win_sp = spo2[w0:w1]
            pl_nan = float(np.isnan(ev_pl).all(axis=1).mean())
            pl_std = np.nanstd(ev_pl) if not np.isnan(ev_pl).all() else 0.0
            sp_bad = float(np.mean(np.isnan(ev_sp) | (ev_sp < 50) | (ev_sp > 100)))
            base = np.nanmedian(spo2[w0:s]) if s > w0 and not np.isnan(spo2[w0:s]).all() else np.nan
            nadir = np.nanmin(win_sp) if not np.isnan(win_sp).all() else np.nan
            meta = dict(event_id=eid, patient=pid, raw_label=raw, label=cls, onset_s=s, offset_s=e,
                        duration_s=e - s, window_start_s=w0, window_end_s=w1,
                        onset_in_window_s=s - w0, offset_in_window_s=e - w0)
            rel = Path("events") / folder / f"{eid}.npz"
            (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / rel, **payload, **{a: np.asarray(b) for a, b in meta.items()})
            ev_rows.append({
                **meta, "category_folder": folder,
                "onset_time": start + pd.Timedelta(seconds=s), "offset_time": start + pd.Timedelta(seconds=e),
                "prev_label": CODE_INFO.get(int(codes[s - 1]), ("NONE",))[0] if s > 0 and codes[s - 1] >= 0 else "MISSING",
                "next_label": CODE_INFO.get(int(codes[e]), ("NONE",))[0] if e < n and codes[e] >= 0 else "MISSING",
                "spo2_baseline": base, "spo2_nadir_window": nadir,
                "spo2_drop": base - nadir if np.isfinite(base) and np.isfinite(nadir) else np.nan,
                "qc_pleth_missing_frac": pl_nan, "qc_pleth_flat": bool(pl_std < 1e-6),
                "qc_spo2_bad_frac": sp_bad,
                "qc_window_truncated": bool(w0 != s - PRE_S or w1 != e + POST_S),
                "npz_file": rel.as_posix(),
            })
        present = z["present"]
        pat_rows.append({
            "patient": pid, "start_time": start, "end_time": start + pd.Timedelta(seconds=n),
            "hours": round(n / 3600, 2), "seconds_with_data": int(present.sum()),
            "missing_seconds": int((~present).sum()),
            "spo2_missing_frac": round(float(np.isnan(spo2).mean()), 4),
            "pleth_missing_frac": round(float(np.isnan(pleth).all(axis=1).mean()), 4),
            **{f"sec_{CODE_INFO[c][1]}": int((codes == c).sum()) for c in CODE_INFO},
        })
        print(f"  {pid}: {k} events")

    ev = pd.DataFrame(ev_rows)
    # Back-to-back events with a different label (e.g. OA directly followed by MA) are separate rows;
    # identical labels with no NONE second between them cannot be separated and appear as one event.
    ev["qc_long_event_gt120s"] = ev["duration_s"] > 120
    ev["qc_ok"] = (ev["qc_pleth_missing_frac"] < 0.2) & ~ev["qc_pleth_flat"] & (ev["qc_spo2_bad_frac"] < 0.2)
    ev.to_csv(OUT / "events_all.csv", index=False)
    for folder, sub in ev.groupby("category_folder"):
        sub.to_csv(OUT / "events" / folder / "_index.csv", index=False)

    order = ["OA", "CA", "MA", "H"]
    counts = ev.pivot_table(index="patient", columns="label", values="event_id", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=order, fill_value=0)
    counts.loc["TOTAL"] = counts.sum()
    counts.to_csv(OUT / "event_counts_by_patient.csv")
    ok = ev[ev["qc_ok"]].pivot_table(index="patient", columns="label", values="event_id", aggfunc="count", fill_value=0)
    ok = ok.reindex(columns=order, fill_value=0)
    ok.loc["TOTAL"] = ok.sum()
    ok.to_csv(OUT / "event_counts_by_patient_qc_ok.csv")

    summary = ev.groupby("label").agg(
        events=("event_id", "size"), patients=("patient", "nunique"),
        duration_median_s=("duration_s", "median"), duration_max_s=("duration_s", "max"),
        spo2_drop_median=("spo2_drop", "median"), qc_ok_events=("qc_ok", "sum"),
        long_gt120s=("qc_long_event_gt120s", "sum"),
    ).reindex(order)
    top = counts.drop(index="TOTAL")
    summary["share_from_top2_patients"] = [
        round(top[c].nlargest(2).sum() / max(1, top[c].sum()), 3) for c in order]
    summary.to_csv(OUT / "class_summary.csv")
    pats = pd.DataFrame(pat_rows).merge(counts.drop(index="TOTAL").add_prefix("n_").reset_index(), on="patient")
    pats.to_csv(OUT / "patients.csv", index=False)
    pd.DataFrame([{"pickle_column": c, "key": k, "fs_hz": fs, "role": r} for c, (k, fs, r) in CHANNELS.items()]
                 ).to_csv(OUT / "channels.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-convert", action="store_true")
    args = ap.parse_args()
    if not args.skip_convert:
        convert()
    extract_events()
    print("Done ->", OUT)
