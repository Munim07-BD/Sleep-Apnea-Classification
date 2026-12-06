# OSASUD pipeline: categorized events and preprocessing

Turns `dataset_OSAS.pickle` (OSASUD) into categorized, quality-checked respiratory events with PPG-derived
respiratory signals, ready for Phase 3 (features and baselines) of the [implementation plan](../implementation%20plan.md).

Sources: the project goal and implementation plan (windows, QC rules, surrogates, leakage rule, folds,
go/no-go), Massie et al. 2023 (`Reference Paper 1.pdf`: PPG-derived respiratory effort, irregular-beat
rejection), `samsung.pdf` (normal-breathing class, probabilistic output), and `preprocess_dataset.ipynb`
(official per-patient table and 60 s windows, used as a cross-check).

## Run

From the repository root, with `dataset_OSAS.pickle` in place:

```bash
python osasud_pipeline/scripts/run_all.py                   # everything, about 35 min
python osasud_pipeline/scripts/run_all.py --skip-convert    # reuse step 1 output (skips the 5 min pickle load)
python osasud_pipeline/scripts/run_all.py --with-waveforms  # also the notebook's 1.2 GB waveform array
```

Needs `numpy pandas scipy scikit-learn matplotlib`. The pickle is opened with a whitelisted unpickler
(`scripts/safe_pickle.py`) that refuses anything but pandas/numpy objects. Output goes to `data/`
(git-ignored, about 1.2 GB) and `reports/`.

| Step | Script | Output |
|---|---|---|
| 1 | `step1_convert.py` | `data/interim/continuous/pNN.npz`, `signals_manifest.csv`, `raw_audit.json` |
| 2 | `step2_ppg.py` | `data/interim/ppg/pNN.npz`: beats, surrogates, PPGDR, PPG pulse rate, per-second QC, 25 Hz PPG |
| 3 | `step3_events.py` | `data/processed/events/...`, `events.csv`, `folds.csv`, `folds_check.csv` |
| 4 | `step4_windows60.py` | `data/processed/windows_60s/` (notebook-style 60 s windows) |
| 5 | `step5_audit.py` | `reports/data_audit.md`, `reports/event_plots/` |

Settings (windows, QC thresholds, filter bands, seed) are all in `scripts/common.py`.

## Categories

| Folder (`data/processed/events/`) | Type | Events | Patients | Pass QC |
|---|---|---|---|---|
| `apnea/obstructive/` | OA | 2033 | 27 | 1814 |
| `apnea/central/` | CA | 588 | 24 | 553 |
| `apnea/mixed/` | MA | 426 | 15 | 405 |
| `hypopnea/` | HYP (untyped in OSASUD) | 3561 | 30 | 3170 |
| `normal_breathing/` | NORMAL (sampled controls) | 1353 | 30 | 1086 |

Event counts match the official notebook's per-patient table for all 30 patients. **Go/no-go: proceed with
three classes** (usable CA 553 from 22 patients, MA 405 from 14; the plan requires >= 100 from >= 8).
Details in [reports/data_audit.md](reports/data_audit.md).

`events.csv` (and `_index.csv` in each folder) starts with the plan's common schema
(`event_id, patient_id, type, onset_s, offset_s, duration_s, quality_flags, dataset`) followed by QC and
context columns: `qc_pass`, `qc_pass_ppg`, `qc_pass_spo2`, the QC fractions, `massie_reject`,
`baseline_overlaps_event`, `recovery30/45/60_overlaps_event`, `overlaps_neighbour`, `gap_to_prev_event_s`,
`window_truncated`, `npz_file`.

## Event files

Each `.npz` holds the window **30 s baseline | event | up to 60 s after** (45 s is the plan's recovery
default; 30 and 60 s can be tested). Positions: `baseline_start_in_window_s`, `onset_in_window_s`,
`offset_in_window_s`, `recovery_end_in_window_s` (45 s).

| Role | Keys |
|---|---|
| Wearable, raw | `pleth` (80 Hz), `pleth_25` (25 Hz, for E5), `spo2`, `spo2_clean` (outside 50-100 % = NaN), `pi` (perfusion index) |
| Wearable, derived from PPG (4 Hz, `surr_fs`) | `bw_80/25` baseline wander, `amp_80/25` pulse amplitude, `ibi_80/25` pulse interval: band-passed 0.1-0.5 Hz, normalised per patient. `ppgdr_80/25`: Massie PPG-derived respiratory effort |
| Wearable, derived (1 Hz) | `pulse_rate_1hz_80/25`, `pulse_amp_1hz_80/25` (not band-passed) |
| Beats | `beat_t_*` (s from window start), `beat_amp_*`, `beat_pp_*`, `beat_implausible_*`, `beat_irregular_*` |
| Effort reference only (E4) | `thorax`, `abdomen` (10 Hz) |
| Excluded from the wearable model | `hr` (monitor HR, source not confirmed optical: plan leakage rule), `flow`, `snore`, `position`, `rr`, `pvcs`, `ecg_i/ii/iii` |
| Labels | `event_per_second` (0 NONE, 1 HYP, 2 OA, 3 CA, 4 MA), `type`, `event_id`, `patient_id` |

Every signal has a `<key>_fs` entry except the 4 Hz surrogates (`surr_fs`) and 1 Hz derived series.

```python
import numpy as np
z = np.load("osasud_pipeline/data/processed/events/apnea/central/p10_e0109.npz")
on, off = int(z["onset_in_window_s"]), int(z["offset_in_window_s"])
ppgdr_event = z["ppgdr_80"][on * 4: off * 4]       # 4 Hz
spo2_window = z["spo2_clean"]                        # 1 Hz
```

Suggested inputs per experiment: E1 `spo2_clean`; E2 PPG keys; E3 E1 + E2; E4 E3 + `thorax`, `abdomen`;
E5 the `_25` versions; E7 OA vs CA rows only. Use `folds.csv` for every experiment.

## Processing summary

- **Events**: runs of identical per-second labels. No two events touch (every event is preceded by a NONE
  second), so none were merged.
- **QC** over baseline + event + 45 s recovery (plan Phase 2): fail if PPG missing > 10 %, PPG flat or
  clipped (stuck on 0 or 195) > 10 %, > 20 % of beats with interval outside 0.33-2.0 s, or SpO2 missing
  > 10 %. Failing events are kept and flagged, not deleted.
- **PPG** (each gap-free stretch >= 20 s): 0.5-8 Hz band-pass, peak detection, three surrogates
  interpolated to 4 Hz and band-passed 0.1-0.5 Hz, normalised with the patient's whole-night median/IQR
  (no labels). PPGDR as in Massie et al.: 0.15 Hz high-pass, peak envelope, minus 6 s moving mean,
  divided by 30 s moving IQR. 25 Hz version: `resample_poly(x, 5, 16)` and the full pipeline rerun.
- **Normal-breathing controls**: event-free stretches whose entire window has no event, durations drawn
  from the same patient's apneas, seed 42.
- **Folds**: `StratifiedGroupKFold(5, shuffle=True, random_state=42)` on QC-passing OA/CA/MA, grouped by
  patient. Every training fold contains all three classes.

## Decisions and caveats

- **Overlapping windows are the norm.** About 90 % of apneas have another event within 30 s before or
  45 s after (`overlaps_neighbour`). The plan asks for results with and without them; "without" leaves
  only ~10 % of events, so the main analysis will have to keep them.
- **Fewer controls than apneas.** The target was one normal-breathing control per apnea; severe patients
  have few long event-free stretches, so 1353 controls were found for 3047 apneas.
- **Central and mixed apneas are concentrated**: p20 and p10 give 52 % of usable CA; p20 and p16 give 54 %
  of usable MA. Fold 3 holds 12 low-event patients, so test-fold sizes are uneven.
- **SpO2 rejection threshold (10 %) is an assumption**; the plan gives none for SpO2.
- **`massie_reject`** (> 20 % irregular pulse intervals in the event) is reported but not part of `qc_pass`;
  it flags 27 % of OA. Massie's vasoconstriction-zone rejection is not implemented.
- **Surrogate sanity check**: the PPGDR's dominant breathing frequency matches the thorax belt in about
  half of 64 s blocks (amplitude 40 %, baseline 34 %, interval 30 %). This shows rate tracking only, not
  that the surrogates separate obstructive from central events.
- Hypopneas are untyped in OSASUD; use UCDDB (`../extracted_data/ucddb/`) for typed hypopneas.
