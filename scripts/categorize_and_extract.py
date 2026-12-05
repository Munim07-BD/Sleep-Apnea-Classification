"""Categorize and extract the UCDDB and Apnea-ECG datasets for the apnea event-typing project.

Usage (from the project root):
    .venv/Scripts/python scripts/categorize_and_extract.py

Output goes to ./extracted_data (see extracted_data/README.md).
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
import wfdb

ROOT = Path(__file__).resolve().parents[1]
UCD_DIR = ROOT / "ucddb-1.0.0" / "files"
AECG_DIR = ROOT / "apnea-ecg-1.0.0" / "apnea-ecg-database-1.0.0"
OUT = ROOT / "extracted_data"

PRE_S, POST_S = 30, 60  # context before onset / after event end (project plan: 30-60 s)

# ---------------------------------------------------------------- UCDDB ----
UCD_TYPE_MAP = {  # raw label -> (event_family, event_type, short class, output folder)
    "APNEA-O": ("apnea", "obstructive", "OA", "apnea/obstructive"),
    "APNEA-C": ("apnea", "central", "CA", "apnea/central"),
    "APNEA-M": ("apnea", "mixed", "MA", "apnea/mixed"),
    "HYP-O": ("hypopnea", "obstructive", "OH", "hypopnea/obstructive"),
    "HYP-C": ("hypopnea", "central", "CH", "hypopnea/central"),
    "HYP-M": ("hypopnea", "mixed", "MH", "hypopnea/mixed"),
    "PB EVENT": ("other", "periodic_breathing", "PB", "other/periodic_breathing"),
    "POSSIBLE": ("other", "possible_event", "POSSIBLE", "other/possible_event"),
}
UCD_STAGES = {0: "Wake", 1: "REM", 2: "S1", 3: "S2", 4: "S3", 5: "S4", 6: "Artifact", 7: "Indeterminate"}
# Channels kept per event. EEG/EOG/EMG are dropped: not wearable and not effort signals.
UCD_CHANNELS = ["SpO2", "Pulse", "ECG", "Flow", "ribcage", "abdo", "Sum", "Sound", "BodyPos"]
CHANNEL_ROLE = {
    "SpO2": "wearable", "Pulse": "wearable (pulse rate from oximeter, not a PPG waveform)",
    "ECG": "cardiac reference (not wearable)", "Flow": "airflow (excluded from wearable model)",
    "ribcage": "thoracic effort (reference model only)", "abdo": "abdominal effort (reference model only)",
    "Sum": "effort sum (reference model only)", "Sound": "snoring (excluded)", "BodyPos": "body position (excluded)",
}

EVENT_RE = re.compile(
    r"^(?P<time>\d\d:\d\d:\d\d)\s+(?P<type>PB EVENT|\S+)\s+(?P<pbcs>PB|CS)?\s*(?P<dur>\d+)"
    r"(?:\s+(?P<low>[\d.]+)\s+(?P<drop>[\d.]+))?\s+(?P<snore>[-+])\s+(?P<arousal>[-+])"
    r"(?:\s+(?P<rate>[-\d.]+)\s+(?P<change>[-\d.]+))?\s*$"
)


def hms_to_s(t: str) -> int:
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def parse_respevt(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        m = EVENT_RE.match(line)
        if m:
            rows.append(m.groupdict())
        elif re.match(r"^\d\d:\d\d:\d\d", line):
            raise ValueError(f"Unparsed event line in {path.name}: {line!r}")
    df = pd.DataFrame(rows)
    for c in ["dur", "low", "drop", "rate", "change"]:
        df[c] = pd.to_numeric(df[c])
    return df


def process_ucddb() -> None:
    out = OUT / "ucddb"
    subj = pd.read_excel(UCD_DIR / "SubjectDetails.xls")
    subj = subj.loc[:, ~subj.columns.str.startswith("Unnamed")]
    subj = subj.rename(columns={"Study Number": "subject"})
    subj["subject"] = subj["subject"].str.lower()

    records = (UCD_DIR / "RECORDS").read_text().split()
    subjects = sorted({r.split("_")[0].replace(".rec", "") for r in records})

    rec_rows, ev_frames = [], []
    (out / "sleep_stages").mkdir(parents=True, exist_ok=True)
    for sid in subjects:
        f = pyedflib.EdfReader(str(UCD_DIR / f"{sid}.rec"))
        labels = f.getSignalLabels()
        start = f.getStartdatetime()
        dur_s = f.getFileDuration()
        start_s = start.hour * 3600 + start.minute * 60 + start.second
        sig = {}
        for ch in UCD_CHANNELS:
            # Some files label the snore channel "Soud" (typo in the source data)
            i = labels.index(ch) if ch in labels else labels.index({"Sound": "Soud"}[ch])
            sig[ch] = (f.readSignal(i).astype(np.float32), f.getSampleFrequency(i), f.getPhysicalDimension(i))
        f.close()
        rec_rows.append({
            "subject": sid, "psg_start_time": start.strftime("%H:%M:%S"), "duration_s": dur_s,
            "all_channels": ";".join(labels),
            "channel_fs": ";".join(f"{c}={sig[c][1]:g}Hz" for c in UCD_CHANNELS),
        })

        # Sleep stages: one value per 30 s epoch
        st = pd.read_csv(UCD_DIR / f"{sid}_stage.txt", header=None, names=["stage"])
        st.insert(0, "epoch", np.arange(len(st)))
        st.insert(1, "onset_s", st["epoch"] * 30)
        st["stage_name"] = st["stage"].map(UCD_STAGES)
        st.to_csv(out / "sleep_stages" / f"{sid}_stages.csv", index=False)

        ev = parse_respevt(UCD_DIR / f"{sid}_respevt.txt")
        ev.insert(0, "subject", sid)
        on = ev["time"].map(hms_to_s) - start_s
        on[on < -3600] += 86400  # event after midnight, recording started before
        ev["onset_s"] = on
        ev["offset_s"] = ev["onset_s"] + ev["dur"]
        fam = ev["type"].map(lambda t: UCD_TYPE_MAP[t])
        ev["event_family"] = fam.str[0]
        ev["event_type"] = fam.str[1]
        ev["class"] = fam.str[2]
        ev["category_folder"] = fam.str[3]
        epoch = (ev["onset_s"] // 30).astype(int)
        ev["sleep_stage_at_onset"] = epoch.map(lambda e: UCD_STAGES.get(st["stage"].iat[e]) if 0 <= e < len(st) else None)
        ev["inside_recording"] = (ev["onset_s"] >= 0) & (ev["offset_s"] <= dur_s)
        ev = ev.rename(columns={"time": "clock_time", "type": "raw_type", "pbcs": "pb_cs_flag", "dur": "duration_s",
                                "low": "spo2_low", "drop": "spo2_drop_pct", "rate": "bt_rate", "change": "bt_change"})
        ev.insert(1, "event_id", [f"{sid}_e{i:04d}" for i in range(len(ev))])

        # Extract signal window per event: [onset - PRE_S, offset + POST_S]
        files, spo2_bad = [], []
        for r in ev.to_dict("records"):
            if not r["inside_recording"]:
                files.append(None); spo2_bad.append(np.nan); continue
            w0, w1 = max(0.0, r["onset_s"] - PRE_S), min(dur_s, r["offset_s"] + POST_S)
            payload = {}
            for ch, (x, fs, unit) in sig.items():
                payload[ch] = x[int(round(w0 * fs)):int(round(w1 * fs))]
                payload[f"{ch}_fs"] = np.float32(fs)
            s = payload["SpO2"]
            spo2_bad.append(float(np.mean((s < 50) | (s > 100))) if len(s) else np.nan)
            meta = dict(event_id=r["event_id"], subject=sid, raw_type=r["raw_type"], event_family=r["event_family"],
                        event_type=r["event_type"], label=r["class"],
                        onset_s=r["onset_s"], offset_s=r["offset_s"], duration_s=r["duration_s"],
                        window_start_s=w0, window_end_s=w1,
                        onset_in_window_s=r["onset_s"] - w0, offset_in_window_s=r["offset_s"] - w0)
            rel = Path("events") / r["category_folder"] / f"{r["event_id"]}.npz"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / rel, **payload, **{k: np.asarray(v) for k, v in meta.items()})
            files.append(rel.as_posix())
        ev["window_start_s"] = (ev["onset_s"] - PRE_S).clip(lower=0)
        ev["window_end_s"] = np.minimum(ev["offset_s"] + POST_S, dur_s)
        ev["qc_spo2_out_of_range_frac"] = spo2_bad
        ev["npz_file"] = files
        ev_frames.append(ev)
        print(f"UCDDB {sid}: {len(ev)} events")

    events = pd.concat(ev_frames, ignore_index=True)
    events.to_csv(out / "events_all.csv", index=False)
    for cls_name, sub in events.groupby("category_folder"):
        sub.to_csv(out / "events" / cls_name / "_index.csv", index=False)

    counts = events.pivot_table(index="subject", columns="class", values="event_id", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=[v[2] for v in UCD_TYPE_MAP.values()], fill_value=0)
    counts.loc["TOTAL"] = counts.sum()
    counts.to_csv(out / "event_counts_by_subject.csv")

    rec = pd.DataFrame(rec_rows).merge(subj, on="subject", how="left")
    per_subj = counts.drop(index="TOTAL").add_prefix("n_").reset_index()
    rec.merge(per_subj, on="subject", how="left").to_csv(out / "subjects.csv", index=False)
    pd.DataFrame([{"channel": c, "role": CHANNEL_ROLE[c]} for c in UCD_CHANNELS]).to_csv(out / "channels.csv", index=False)


# ------------------------------------------------------------- Apnea-ECG ---
AECG_GROUP = {"a": "apnea", "b": "borderline", "c": "control", "x": "test_unlabeled"}


def parse_aecg_info() -> pd.DataFrame:
    cols = ["record", "length_min", "non_apnea_min", "apnea_min", "hours_with_apnea",
            "AI", "HI", "AHI", "age", "sex", "height_cm", "weight_kg"]
    rows = []
    for line in (AECG_DIR / "additional-information.txt").read_text().splitlines():
        p = line.split()
        if len(p) >= 12 and re.fullmatch(r"[abcx]\d\d", p[0]):
            rows.append(p[:12])
    df = pd.DataFrame(rows, columns=cols)
    for c in cols:
        if c not in ("record", "sex"):
            df[c] = pd.to_numeric(df[c])
    return df


def process_apnea_ecg() -> None:
    out = OUT / "apnea_ecg"
    info = parse_aecg_info()
    names = (AECG_DIR / "RECORDS").read_text().split()
    base = [n for n in names if re.fullmatch(r"[abcx]\d\d", n)]
    resp = {n[:-1] for n in names if n.endswith("r") and not n.endswith("er")}

    label_rows, rec_rows = [], []
    for rec in base:
        group = AECG_GROUP[rec[0]]
        has_lab = (AECG_DIR / f"{rec}.apn").exists()
        r = wfdb.rdrecord(str(AECG_DIR / rec))
        fs = r.fs
        ecg = r.p_signal[:, 0].astype(np.float32)
        n_min = len(ecg) // int(60 * fs)

        if has_lab:
            ann = wfdb.rdann(str(AECG_DIR / rec), "apn")
            lab = dict(zip((ann.sample // int(60 * fs)).tolist(), ann.symbol))
        else:
            lab = {}
        labels = np.array([lab.get(i, "U") for i in range(n_min)])  # A / N / U(nlabeled)

        # R-peaks (machine QRS annotations)
        qrs = wfdb.rdann(str(AECG_DIR / rec), "qrs")
        (out / "rpeaks").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"sample": qrs.sample, "time_s": qrs.sample / fs}).to_csv(out / "rpeaks" / f"{rec}_rpeaks.csv", index=False)

        # Extra signals (Resp C/A/N, SpO2) for the 8 "r" records
        extra = None
        if rec in resp:
            rr = wfdb.rdrecord(str(AECG_DIR / f"{rec}r"))
            extra = {n.replace(" ", "_"): rr.p_signal[:, i].astype(np.float32) for i, n in enumerate(rr.sig_name)}

        seg = int(60 * fs)
        for cls, name in (("A", "apnea"), ("N", "normal"), ("U", "unlabeled")):
            idx = np.where(labels == cls)[0]
            if len(idx) == 0:
                continue
            payload = {"ECG": np.stack([ecg[i * seg:(i + 1) * seg] for i in idx]), "minute_index": idx,
                       "fs": np.float32(fs), "record": np.asarray(rec), "label": np.asarray(cls)}
            folder = out / "minutes" / name
            if extra is not None:
                n_ok = len(next(iter(extra.values()))) // seg
                keep = idx[idx < n_ok]
                payload["ECG"] = payload["ECG"][: len(keep)]
                payload["minute_index"] = keep
                for k, v in extra.items():
                    payload[k] = np.stack([v[i * seg:(i + 1) * seg] for i in keep])
                folder = out / "minutes_with_resp_spo2" / name
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"{rec}.npz", **payload)

        for i, l in enumerate(labels):
            label_rows.append({"record": rec, "group": group, "minute": i, "start_s": i * 60,
                               "label": {"A": "apnea", "N": "normal", "U": "unlabeled"}[l]})
        rec_rows.append({"record": rec, "group": group, "labeled": has_lab, "has_resp_spo2": rec in resp,
                         "fs_hz": fs, "n_minutes": n_min, "n_apnea_min": int((labels == "A").sum()),
                         "n_normal_min": int((labels == "N").sum())})
        print(f"Apnea-ECG {rec}: {n_min} min, group={group}, labeled={has_lab}, resp={rec in resp}")

    recs = pd.DataFrame(rec_rows).merge(info, on="record", how="left")
    recs.to_csv(out / "records.csv", index=False)
    pd.DataFrame(label_rows).to_csv(out / "minute_labels.csv", index=False)
    for g, sub in recs.groupby("group"):
        sub.to_csv(out / f"records_{g}.csv", index=False)


if __name__ == "__main__":
    for d in (OUT / "ucddb", OUT / "apnea_ecg"):
        if d.exists():
            shutil.rmtree(d)
    process_ucddb()
    process_apnea_ecg()
    print("Done ->", OUT)
