"""Step 3: event table, categorized event windows, QC, normal-breathing controls, patient-wise folds.

Events: consecutive seconds with the same label (plan Phase 1, item 4).
Window per event: baseline 30 s | event | recovery 45 s (30 and 60 s also stored), plan Phase 2.
Normal-breathing controls (samsung.pdf: "PPG segment -> Normal breathing"): random event-free stretches
with durations drawn from the same patient's apneas; their whole window contains no event.

Outputs (data/processed/):
  events/<category>/<id>.npz, events/<category>/_index.csv
  events.csv          common-schema event table (plan section 5) + QC and overlap columns
  folds.csv           patient -> outer fold (StratifiedGroupKFold, 5 folds, seed 42) on QC-passing OA/CA/MA
  folds_check.csv     class counts per fold, train-fold class coverage
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import (APNEA_TYPES, BASELINE_S, CHANNELS, CODE_TO_TYPE, CONTINUOUS, EVENTS_DIR, MASSIE_MAX_IRREGULAR,
                    PPG_DIR, PROCESSED, QC_MAX_IMPLAUSIBLE_BEATS, QC_MAX_PPG_FLAT_CLIPPED, QC_MAX_PPG_MISSING,
                    QC_MAX_SPO2_MISSING, RECOVERY_S, RECOVERY_TEST_S, SEED, STORE_POST_S, SURR_FS, TYPE_FOLDER,
                    WEARABLE_FS, patient_files, runs, true_segments)

SURR_KEYS = ("bw", "amp", "ibi", "ppgdr")
BEAT_KEYS = ("t", "amp", "pp", "implausible", "irregular")


def qc_and_context(z, p, on: int, off: int) -> dict:
    """QC over the analysis window [on-30, off+45) and overlap with neighbouring events."""
    n = len(z["event"])
    codes = z["event"]
    a0, a1 = max(0, on - BASELINE_S), min(n, off + RECOVERY_S)
    miss = float(p["qc_ppg_missing_s"][a0:a1].mean())
    flat = float((p["qc_ppg_flat_s"][a0:a1] | p["qc_ppg_clipped_s"][a0:a1]).mean())
    spo2_miss = float(np.isnan(p["spo2_clean"][a0:a1]).mean())
    bt = p["beat_t_80"]
    in_win = (bt >= a0) & (bt < a1)
    in_evt = (bt >= on) & (bt < off)
    implaus = float(p["beat_implausible_80"][in_win].mean()) if in_win.any() else 1.0
    irreg = float(p["beat_irregular_80"][in_evt].mean()) if in_evt.any() else 1.0
    fails = [name for name, bad in (
        ("ppg_missing", miss > QC_MAX_PPG_MISSING),
        ("ppg_flat_or_clipped", flat > QC_MAX_PPG_FLAT_CLIPPED),
        ("pulse_intervals_implausible", implaus > QC_MAX_IMPLAUSIBLE_BEATS),
        ("spo2_missing", spo2_miss > QC_MAX_SPO2_MISSING)) if bad]
    ppg_ok = not any(f.startswith(("ppg", "pulse")) for f in fails)
    ctx = {
        "qc_ppg_missing_frac": round(miss, 3), "qc_ppg_flat_clipped_frac": round(flat, 3),
        "qc_spo2_missing_frac": round(spo2_miss, 3), "qc_implausible_beat_frac": round(implaus, 3),
        "qc_massie_irregular_frac": round(irreg, 3), "n_beats_window": int(in_win.sum()),
        "quality_flags": ";".join(fails), "qc_pass_ppg": ppg_ok, "qc_pass_spo2": "spo2_missing" not in fails,
        "qc_pass": not fails, "massie_reject": irreg > MASSIE_MAX_IRREGULAR,
        "baseline_overlaps_event": bool((codes[max(0, on - BASELINE_S):on] > 0).any()),
        "window_truncated": on - BASELINE_S < 0 or off + STORE_POST_S > n,
        "missing_rows_in_window": int((codes[a0:a1] < 0).sum()),
    }
    for r in sorted({RECOVERY_S, *RECOVERY_TEST_S}):
        ctx[f"recovery{r}_overlaps_event"] = bool((codes[off:min(n, off + r)] > 0).any())
    ctx["overlaps_neighbour"] = ctx["baseline_overlaps_event"] or ctx[f"recovery{RECOVERY_S}_overlaps_event"]
    return ctx


def save_window(z, p, row: dict, folder: str) -> str:
    n = len(z["event"])
    on, off = row["onset_s"], row["offset_s"]
    w0, w1 = max(0, on - BASELINE_S), min(n, off + STORE_POST_S)
    pay = {}
    for key, fs, _ in CHANNELS.values():
        pay[key] = z[key][w0 * fs:w1 * fs]
        pay[f"{key}_fs"] = np.int32(fs)
    pay["spo2_clean"] = p["spo2_clean"][w0:w1]
    pay["pleth_25"] = p["pleth_25"][w0 * WEARABLE_FS:w1 * WEARABLE_FS]
    pay["pleth_25_fs"] = np.int32(WEARABLE_FS)
    pay["surr_fs"] = np.int32(SURR_FS)
    for v in ("80", "25"):
        for k in SURR_KEYS:
            pay[f"{k}_{v}"] = p[f"{k}_{v}"][w0 * SURR_FS:w1 * SURR_FS]
        pay[f"pulse_rate_1hz_{v}"] = p[f"pulse_rate_1hz_{v}"][w0:w1]
        pay[f"pulse_amp_1hz_{v}"] = p[f"pulse_amp_1hz_{v}"][w0:w1]
        bt = p[f"beat_t_{v}"]
        m = (bt >= w0) & (bt < w1)
        for k in BEAT_KEYS:
            pay[f"beat_{k}_{v}"] = p[f"beat_{k}_{v}"][m] - (w0 if k == "t" else 0)
    pay["event_per_second"] = z["event"][w0:w1]
    meta = {"event_id": row["event_id"], "patient_id": row["patient_id"], "type": row["type"],
            "onset_s": on, "offset_s": off, "duration_s": off - on, "window_start_s": w0, "window_end_s": w1,
            "onset_in_window_s": on - w0, "offset_in_window_s": off - w0,
            "baseline_start_in_window_s": max(0, on - BASELINE_S) - w0,
            "recovery_end_in_window_s": min(n, off + RECOVERY_S) - w0}
    rel = f"events/{folder}/{row['event_id']}.npz"
    np.savez_compressed(PROCESSED / rel, **pay, **{k: np.asarray(v) for k, v in meta.items()})
    return rel


def sample_controls(z, durations: np.ndarray, n_target: int, rng) -> list[tuple[int, int]]:
    codes = z["event"]
    n = len(codes)
    free = true_segments(codes == 0, min_len=BASELINE_S + STORE_POST_S + 10)
    if not free or n_target == 0:
        return []
    lens = np.array([e - s for s, e in free], float)
    taken = np.zeros(n, bool)
    out = []
    for _ in range(n_target * 50):
        if len(out) >= n_target:
            break
        d = int(rng.choice(durations))
        i = rng.choice(len(free), p=lens / lens.sum())
        s, e = free[i]
        lo, hi = s + BASELINE_S, e - STORE_POST_S - d
        if hi <= lo:
            continue
        on = int(rng.integers(lo, hi))
        w = slice(on - BASELINE_S, on + d + STORE_POST_S)
        if taken[w].any():
            continue
        taken[w] = True
        out.append((on, on + d))
    return sorted(out)


def make_folds(ev: pd.DataFrame) -> None:
    use = ev[ev["type"].isin(APNEA_TYPES) & ev["qc_pass"]]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_of = {}
    for k, (_, test) in enumerate(sgkf.split(use, use["type"], groups=use["patient_id"])):
        for pid in use["patient_id"].iloc[test].unique():
            fold_of[pid] = k
    pats = sorted(ev["patient_id"].unique())
    folds = pd.DataFrame({"patient_id": pats, "fold": [fold_of.get(p, -1) for p in pats]})
    folds.to_csv(PROCESSED / "folds.csv", index=False)
    rows = []
    for k in range(5):
        test_p = set(folds.loc[folds.fold == k, "patient_id"])
        te = use[use.patient_id.isin(test_p)]["type"].value_counts()
        tr = use[~use.patient_id.isin(test_p)]["type"].value_counts()
        rows.append({"fold": k, "test_patients": len(test_p),
                     **{f"test_{t}": int(te.get(t, 0)) for t in APNEA_TYPES},
                     **{f"train_{t}": int(tr.get(t, 0)) for t in APNEA_TYPES},
                     "train_has_all_classes": all(tr.get(t, 0) > 0 for t in APNEA_TYPES)})
    check = pd.DataFrame(rows)
    check.to_csv(PROCESSED / "folds_check.csv", index=False)
    assert all(set(folds.loc[folds.fold == k, "patient_id"]).isdisjoint(folds.loc[folds.fold != k, "patient_id"])
               for k in range(5))
    print(check.to_string(index=False))


def main() -> None:
    if EVENTS_DIR.exists():
        shutil.rmtree(EVENTS_DIR)
    for folder in TYPE_FOLDER.values():
        (EVENTS_DIR / folder).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for f in patient_files(CONTINUOUS):
        z = np.load(f)
        p = np.load(PPG_DIR / f.name)
        pid = str(z["patient"])
        found = [(s, e, CODE_TO_TYPE[int(c)]) for s, e, c in runs(z["event"]) if c > 0]
        prev_end = None
        for i, (s, e, t) in enumerate(found):
            row = {"event_id": f"{pid}_e{i + 1:04d}", "patient_id": pid, "type": t, "onset_s": s, "offset_s": e,
                   "duration_s": e - s, "dataset": "OSASUD",
                   "prev_label": CODE_TO_TYPE.get(int(z["event"][s - 1]), "NONE") if s > 0 else "START",
                   "gap_to_prev_event_s": s - prev_end if prev_end is not None else np.nan}
            prev_end = e
            row.update(qc_and_context(z, p, s, e))
            row["npz_file"] = save_window(z, p, row, TYPE_FOLDER[t])
            rows.append(row)
        apnea_d = np.array([e - s for s, e, t in found if t in APNEA_TYPES])
        pool = apnea_d if len(apnea_d) else np.array([e - s for s, e, _ in found] or [20])
        n_target = sum(t in APNEA_TYPES for *_, t in found)
        for j, (s, e) in enumerate(sample_controls(z, pool, n_target, rng)):
            row = {"event_id": f"{pid}_n{j + 1:04d}", "patient_id": pid, "type": "NORMAL", "onset_s": s,
                   "offset_s": e, "duration_s": e - s, "dataset": "OSASUD", "prev_label": "NONE",
                   "gap_to_prev_event_s": np.nan}
            row.update(qc_and_context(z, p, s, e))
            row["npz_file"] = save_window(z, p, row, TYPE_FOLDER["NORMAL"])
            rows.append(row)
        print(f"  {pid}: {len(found)} events, {n_target} apneas -> controls sampled")

    ev = pd.DataFrame(rows)
    first = ["event_id", "patient_id", "type", "onset_s", "offset_s", "duration_s", "quality_flags", "dataset"]
    ev = ev[first + [c for c in ev.columns if c not in first]]
    ev.to_csv(PROCESSED / "events.csv", index=False)
    for t, folder in TYPE_FOLDER.items():
        ev[ev["type"] == t].to_csv(EVENTS_DIR / folder / "_index.csv", index=False)
    print(ev.groupby("type").agg(n=("event_id", "size"), patients=("patient_id", "nunique"),
                                 qc_pass=("qc_pass", "sum"), overlaps=("overlaps_neighbour", "sum")).to_string())
    make_folds(ev)


if __name__ == "__main__":
    main()
