"""Step 1: dataset_OSAS.pickle -> one continuous file per patient + raw audit facts.

Outputs (data/interim/):
  continuous/pNN.npz        every channel as a flat float32 array on a gap-free 1 s grid,
                            `event` per second (-1 no row, 0 NONE, 1 HYP, 2 OA, 3 CA, 4 MA)
  signals_manifest.csv      common schema "Signals" table (plan section 5)
  raw_audit.json            columns, dtypes, label encodings, missing values, samples per row, continuity
"""
from __future__ import annotations

import json
import shutil
from collections import Counter

import numpy as np
import pandas as pd

import safe_pickle
from common import CHANNELS, CONTINUOUS, EVENT_CODES, INTERIM, PICKLE


def _lengths(series: pd.Series) -> Counter:
    return Counter(np.size(v) if isinstance(v, np.ndarray) else (0 if v is None else -1) for v in series.values)


def _stack(series: pd.Series, n: int) -> np.ndarray:
    out = np.full((len(series), n), np.nan, dtype=np.float32)
    for i, v in enumerate(series.values):
        if isinstance(v, np.ndarray) and v.size == n:
            out[i] = v
    return out.ravel()


def main() -> None:
    print("Loading pickle with the whitelisted unpickler (a few minutes)...")
    df = safe_pickle.load(PICKLE)

    audit = {"rows": int(len(df)), "columns": list(df.columns),
             "dtypes": {c: str(t) for c, t in df.dtypes.items()},
             "patients": sorted(df["patient"].unique(), key=int),
             "event_values": df["event"].value_counts(dropna=False).to_dict(),
             "anomaly_equals_event_not_none": bool((df["anomaly"].astype(bool) == (df["event"] != "NONE")).all()),
             "scalar_missing": {}, "samples_per_row": {}, "array_rows_all_nan": {}, "continuity": {}}
    for col, (key, fs, _) in CHANNELS.items():
        if fs == 1:
            audit["scalar_missing"][col] = int(df[col].isna().sum())
        else:
            lens = _lengths(df[col])
            audit["samples_per_row"][col] = {str(k): int(v) for k, v in lens.items()}
            audit["array_rows_all_nan"][col] = int(sum(
                1 for v in df[col].values if not isinstance(v, np.ndarray) or np.isnan(v).all()))

    if CONTINUOUS.exists():
        shutil.rmtree(CONTINUOUS)
    CONTINUOUS.mkdir(parents=True)
    manifest = []
    for pid in audit["patients"]:
        sub = df[df["patient"] == pid]
        t_raw = sub["timestamp_datetime"].values.astype("datetime64[s]")
        sub = sub.iloc[np.argsort(t_raw, kind="stable")]
        n_dup = int(sub["timestamp_datetime"].duplicated().sum())
        sub = sub.drop_duplicates("timestamp_datetime")
        t = sub["timestamp_datetime"].values.astype("datetime64[s]")
        pos = ((t - t[0]) // np.timedelta64(1, "s")).astype(np.int64)
        n = int(pos[-1]) + 1
        name = f"p{int(pid):02d}"
        audit["continuity"][name] = {"rows": int(len(sub)), "grid_seconds": n, "missing_seconds": n - len(sub),
                                     "duplicate_timestamps": n_dup,
                                     "was_sorted": bool(np.all(np.diff(t_raw.astype(np.int64)) >= 0))}
        payload = {"patient": np.asarray(name), "start_time": np.asarray(str(t[0])),
                   "present": np.zeros(n, bool), "event": np.full(n, -1, np.int8)}
        payload["present"][pos] = True
        payload["event"][pos] = sub["event"].map(EVENT_CODES).to_numpy(np.int8)
        for col, (key, fs, _) in CHANNELS.items():
            x = np.full(n * fs, np.nan, np.float32)
            if fs == 1:
                x[pos] = sub[col].to_numpy(np.float32)
            else:
                x[(pos[:, None] * fs + np.arange(fs)).ravel()] = _stack(sub[col], fs)
            payload[key] = x
            payload[f"{key}_fs"] = np.int32(fs)
            manifest.append({"patient_id": name, "signal_name": key, "fs_hz": fs, "start_time": str(t[0]),
                             "n_samples": len(x), "missing_frac": round(float(np.isnan(x).mean()), 4),
                             "file": f"data/interim/continuous/{name}.npz"})
        np.savez_compressed(CONTINUOUS / f"{name}.npz", **payload)
        print(f"  {name}: {len(sub)} s, {n - len(sub)} missing s, {n_dup} duplicates")

    pd.DataFrame(manifest).to_csv(INTERIM / "signals_manifest.csv", index=False)
    (INTERIM / "raw_audit.json").write_text(json.dumps(audit, indent=1, default=str))


if __name__ == "__main__":
    main()
