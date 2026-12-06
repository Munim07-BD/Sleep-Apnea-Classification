"""Step 4: the official notebook's 60 s windows (preprocess_dataset.ipynb, cell 4), from the continuous files.

Disjoint 60 s windows per patient; the last incomplete window is dropped, as in the notebook.
Patients are in numeric order (the notebook uses pickle order); `patients.npy` gives the patient per row.

Outputs (data/processed/windows_60s/):
  derived.npy   (N, 60, 5)  HR, SpO2, PI, RR, PVCs        - same columns as the notebook's derived_data
  labels.npy    (N, 60)     event code per second: 0 NONE, 1 HYPOPNEA, 2 OA, 3 CA, 4 MA
  anomaly.npy   (N, 60)     event != NONE
  patients.npy  (N,)
  windows.csv               per window: patient, start_s, seconds of each class, dominant class
  waveform.npy  (N, 60, 80, 4) pleth, ecg_i, ecg_ii, ecg_iii   - only with --with-waveforms (about 1.2 GB)
"""
from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd

from common import CODE_TO_TYPE, CONTINUOUS, WINDOWS_DIR, patient_files

DERIVED = ["hr", "spo2", "pi", "rr", "pvcs"]
WAVES = ["pleth", "ecg_i", "ecg_ii", "ecg_iii"]
W = 60


def main(with_waveforms: bool) -> None:
    if WINDOWS_DIR.exists():
        shutil.rmtree(WINDOWS_DIR)
    WINDOWS_DIR.mkdir(parents=True)
    files = patient_files(CONTINUOUS)
    sizes = [len(np.load(f)["event"]) // W for f in files]
    total = sum(sizes)
    derived = np.empty((total, W, len(DERIVED)), np.float32)
    labels = np.empty((total, W), np.int8)
    patients, table = [], []
    wave = (np.lib.format.open_memmap(WINDOWS_DIR / "waveform.npy", "w+", np.float32, (total, W, 80, len(WAVES)))
            if with_waveforms else None)
    r = 0
    for f, m in zip(files, sizes):
        z = np.load(f)
        pid = str(z["patient"])
        derived[r:r + m] = np.stack([z[k][:m * W].reshape(m, W) for k in DERIVED], axis=-1)
        lab = z["event"][:m * W].reshape(m, W)
        labels[r:r + m] = lab
        if wave is not None:
            wave[r:r + m] = np.stack([z[k][:m * W * 80].reshape(m, W, 80) for k in WAVES], axis=-1)
        patients += [pid] * m
        for i in range(m):
            counts = {t: int((lab[i] == c).sum()) for c, t in CODE_TO_TYPE.items()}
            ev = {t: v for t, v in counts.items() if v}
            table.append({"row": r + i, "patient_id": pid, "window_index": i, "start_s": i * W,
                          "sec_NONE": int((lab[i] == 0).sum()), **{f"sec_{t}": v for t, v in counts.items()},
                          "dominant_event_type": max(ev, key=ev.get) if ev else "NONE",
                          "has_event": bool(ev)})
        print(f"  {pid}: {m} windows (dropped last {len(z['event']) - m * W} s)")
        r += m
    np.save(WINDOWS_DIR / "derived.npy", derived)
    np.save(WINDOWS_DIR / "labels.npy", labels)
    np.save(WINDOWS_DIR / "anomaly.npy", labels > 0)
    np.save(WINDOWS_DIR / "patients.npy", np.array(patients))
    pd.DataFrame(table).to_csv(WINDOWS_DIR / "windows.csv", index=False)
    if wave is not None:
        wave.flush()
    print(f"windows: {total} (notebook reports 16008)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-waveforms", action="store_true")
    main(ap.parse_args().with_waveforms)
