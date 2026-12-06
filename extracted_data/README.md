# Extracted data

## Overview: what each source is good for (roles from the project plan, section 4.1)

| Folder | Role in the project | Event-type labels? | PPG? | Size |
|---|---|---|---|---|
| `osasud/` | **Primary development set** (E1-E7) | OA / CA / MA (+ untyped hypopnea) | Yes, finger 80 Hz | 649 MB |
| `ucddb/` | SpO2 and effort experiments, second labelled set | OA / CA / MA, typed hypopneas | No (pulse rate only) | 144 MB |
| `simulated_apnoea/` | Testing respiration extraction from PPG only | Breath-hold vs. normal (estimated timing) | Yes, neck 250 Hz red + IR | 37 MB |
| `challenge2018/` | Optional unlabeled SaO2/effort pretraining | **None** (test set) | No | *removed* |
| `apnea_ecg/` | Whole-night apnea detection extension, ECG features | Apnea/normal per minute only | No | 444 MB |
| `reference/` | Planning external validation (MESA) and dataset search | - | - | <1 MB |

| Folder | Source | Built by |
|---|---|---|
| `osasud/` | `dataset_OSAS.pickle` | `python scripts/osasud_extract.py` (add `--skip-convert` to reuse `continuous/`) |
| `ucddb/`, `apnea_ecg/` | `ucddb-1.0.0/`, `apnea-ecg-1.0.0/` | `python scripts/categorize_and_extract.py` |
| `simulated_apnoea/`, `challenge2018/`, `reference/` | `respiratory and pulse oximetry ... apnoeaevents/`, `challenge-2018-1.0.0/`, `little files/` | `python scripts/extract_extra_datasets.py` |

**Not extracted (and why)**
- `you-snooze-you-win-...-2018-1.0.0/`: the Challenge 2018 web package (papers, sample code, scoring);
  it duplicates `challenge-2018-1.0.0/` (same `new-arousals.zip`) and contains no recordings.
- `new-arousals.zip`: arousal/sleep-stage targets for the 994 Challenge *training* records, whose
  signals are not in the project folder; it holds no apnea-type labels. The OA/CA/MA labels of
  Challenge 2018 are in the training records' `.arousal` annotation files, which would have to be downloaded.
- `little files/ICD_codes_CI*.csv`: dementia / Alzheimer's diagnosis codes (G30, G31, F01-F03) from BDSP,
  not related to sleep apnea typing.
- `little files/mesa-data-dictionary-0.1.0-domains.csv`: older version of the 0.8.0 file that was used.

The raw data is never modified. The pickle is loaded with a whitelisted unpickler
(`scripts/safe_pickle.py`) that refuses anything other than pandas/numpy objects.

## 0. OSASUD (`osasud/`) — primary development set (has the PPG waveform)

30 stroke-unit patients, one night each, labelled **per second** as NONE / HYPOPNEA /
APNEA-OBSTRUCTIVE / APNEA-CENTRAL / APNEA-MIXED. Each run of identically labelled seconds
is one event (every event in this data is preceded by a NONE second, so none were merged).
Hypopneas are **not typed** in OSASUD.

| Folder | Class | Events | Patients | Pass QC | Share from top 2 patients |
|---|---|---|---|---|---|
| `events/apnea/obstructive/` | OA | 2033 | 27 | 1823 | 32% |
| `events/apnea/central/` | CA | 588 | 24 | 556 | 51% (p20: 177, p10: 122) |
| `events/apnea/mixed/` | MA | 426 | 15 | 406 | 54% (p20: 123, p16: 106) |
| `events/hypopnea/untyped/` | H | 3561 | 30 | 3190 | 22% |

```
osasud/
  events/<class>/pNN_eNNNN.npz   window: 30 s before onset -> 60 s after event end
  events/<class>/_index.csv      rows of events_all.csv for that folder
  events_all.csv                 onset/offset (s from recording start and clock time), duration,
                                 SpO2 baseline/nadir/drop, label of neighbouring seconds, QC flags, npz path
  event_counts_by_patient.csv    patient x class counts (the week 1-2 data report)
  event_counts_by_patient_qc_ok.csv  same, only events passing QC
  class_summary.csv              per class: count, patients, durations, SpO2 drop, concentration
  patients.csv                   recording length, missing PPG/SpO2 fraction, counts per class
  channels.csv                   channel -> key, sampling rate, role (wearable / effort reference / excluded)
  continuous/pNN.npz             whole night per patient, all channels on a gap-free 1 s grid
                                 (for later whole-night detection; avoids reloading the 3.3 GB pickle)
```

**Keys in every npz** (flattened time series, `<key>_fs` gives the rate):

| Role (project plan 4.2) | Keys |
|---|---|
| Wearable model inputs | `pleth` (PPG, 80 Hz), `spo2`, `hr`, `pi` (1 Hz) |
| Effort reference only (E4) | `thorax`, `abdomen` (10 Hz) |
| Excluded from wearable model | `flow` (20 Hz), `snore`, `position` (10 Hz), `rr`, `pvcs` (1 Hz), `ecg_i/ii/iii` (80 Hz) |

Event files also hold `event_per_second` (0 NONE, 1 H, 2 OA, 3 CA, 4 MA), `label`, `onset_in_window_s`,
`offset_in_window_s`, `duration_s`. Continuous files hold `event` (-1 = no data) and `start_time`.

```python
import numpy as np
z = np.load("osasud/events/apnea/mixed/p01_e0047.npz")
ppg, fs = z["pleth"], int(z["pleth_fs"])            # 80 Hz
on, off = int(z["onset_in_window_s"]), int(z["offset_in_window_s"])
ppg_event = ppg[on * fs: off * fs]
```

**QC** (`qc_ok` in `events_all.csv`): PPG missing in <20 % of event seconds, PPG not flat, SpO2
missing/outside 50-100 % in <20 %. 633 of 6608 events fail; failures are kept, only flagged.
Patients p17 and p28 are missing ~66-73 % of their PPG/SpO2.

**Data caveats for the go/no-go decision:** central and mixed apneas are concentrated in a few
patients (p20, p10, p16, p30, p21), so patient-wise CV folds will be uneven; stratify folds by these
patients. The pickle's `anomaly` column was not kept because it is exactly `event != NONE`.

## 1. UCDDB (`ucddb/`) — SpO2 and effort experiments (no PPG waveform)

25 overnight PSGs, expert-scored respiratory events **with type labels**. No PPG waveform
(the `Pulse` channel is pulse *rate* from the oximeter).

```
ucddb/
  events/
    apnea/obstructive/        OA   216 events, 15 subjects
    apnea/central/            CA   343 events, 20 subjects
    apnea/mixed/              MA   136 events, 13 subjects
    hypopnea/obstructive/     OH  1433 events (later extension)
    hypopnea/central/         CH  1076 events
    hypopnea/mixed/           MH   114 events
    other/periodic_breathing/ PB    91 events (only 2 subjects)
    other/possible_event/     POSSIBLE 19 events (scorer unsure; NOT the "indeterminate" class)
    <each folder>/_index.csv  rows of events_all.csv for that folder
  events_all.csv              every event: subject, clock time, onset_s/offset_s from PSG start,
                              class, SpO2 low/drop, snore, arousal, sleep stage, QC flag, npz path
  event_counts_by_subject.csv subject x class counts (the week 1-2 "data report")
  subjects.csv                demographics, AHI, PSG start, channel list, per-class counts
  channels.csv                channel -> role (wearable / effort reference / excluded)
  sleep_stages/<id>_stages.csv  30 s epochs: 0 Wake, 1 REM, 2 S1, 3 S2, 4 S3, 5 S4
```

**Event files** (`<subject>_eNNNN.npz`): window from 30 s before onset to 60 s after event end.
Keys: `SpO2, Pulse, Flow, ribcage, abdo, Sum, Sound, BodyPos` (8 Hz), `ECG` (128 Hz), each with a
`<channel>_fs` key, plus `label, raw_type, subject, onset_s, offset_s, duration_s,
onset_in_window_s, offset_in_window_s`. EEG/EOG/EMG were not extracted.

```python
import numpy as np
z = np.load("ucddb/events/apnea/central/ucddb006_e0003.npz")
spo2, fs = z["SpO2"], float(z["SpO2_fs"]); t0 = float(z["onset_in_window_s"])
```

Wearable model inputs: `SpO2`, `Pulse`. Effort reference model (E4): add `ribcage`, `abdo`, `Sum`.

**Data caveats** (relevant to the go/no-go decision in the plan):
- Central and mixed apneas are concentrated in a few subjects: ucddb025 has 109/343 CA and 73/136 MA;
  ucddb027 has 77 CA and 30 MA; ucddb006 has 60 CA. Patient-wise splits will be strongly affected by this.
- 10 of 25 subjects have zero obstructive apneas.

## 2. Apnea-ECG (`apnea_ecg/`) — no event types

70 overnight ECGs labelled per **minute** as apnea (A, includes hypopnea) or normal (N).
It **cannot** be used to train OA/CA/MA typing. It is useful for apnea vs. normal detection
(the "whole-night detection" extension) and for ECG/heart-rate features.

```
apnea_ecg/
  records.csv, records_<group>.csv  group = apnea (a01-a20) / borderline (b01-b05) /
                                    control (c01-c10) / test_unlabeled (x01-x35, no labels released)
  minute_labels.csv                 record, minute, start_s, label (apnea / normal / unlabeled)
  minutes/{apnea,normal,unlabeled}/<rec>.npz
        ECG [n_minutes, 6000] at 100 Hz, minute_index, fs, record, label
  minutes_with_resp_spo2/{apnea,normal,unlabeled}/<rec>.npz
        the 8 records with extra channels (a01-a04, b01, c01-c03): ECG plus
        Resp_C (chest), Resp_A (abdomen), Resp_N (nasal airflow), SpO2, all at 100 Hz
  rpeaks/<rec>_rpeaks.csv           machine-detected QRS times (sample, time_s)
```

Minutes past the last label, and the final partial minute, are marked `unlabeled`.

## 3. Simulated apnoea (`simulated_apnoea/`) — respiration extraction from PPG

20 healthy awake adults breathing through a CPAP-style circuit at 0, 4 and 8 cmH2O. Each trial is
about 60 s. No real sleep events: the "apneas" are voluntary breath holds.

```
simulated_apnoea/
  trials/normal_breathing/   60 trials  S<NN>_<0|4|8>cmH2O_normal.npz
  trials/simulated_apnea/    80 trials  S<NN>_<4|8>cmH2O_apnea<1|2>.npz
  trials/<folder>/_index.csv
  baseline/S<NN>_baseline.npz  20 s resting neck PPG per subject
  trials.csv                   all trials: subject, pressure, condition, durations, estimated breath hold
  subjects.csv                 demographics (age, BMI, neck circumference, fitness, smoker ...)
```

npz keys: `ppg_red_pd1..4` (660 nm) and `ppg_ir_pd1..4` (940 nm), raw photodiode volts at 250 Hz
(`ppg_time_s`); `gauge_pressure_cmH2O`, `diff_pressure_cmH2O` (inspiratory flow surrogate) with
their own irregular clock `pq_time_s` (~333 Hz). Both clocks start at 0 for the trial.
Only the valid part of each inline file was kept (the last ~10,000 rows of every file are padding).

**Estimated breath hold** (`est_apnea_start_s`, `est_apnea_end_s`, apnea trials only): **not supplied
by the dataset**; derived here as the longest stretch (>= 5 s) where the differential pressure is flat
(1 s rolling std < 15 % of the trial's 75th percentile). Found in 72/80 apnea trials (median 13 s,
range 6-26 s) and in 0/60 normal trials. Check the 8 missed trials by eye before relying on them.

## 4. Challenge 2018 (`challenge2018/`) — unlabeled PSGs

> **Removed (2026-12-06).** The Challenge 2018 recordings and this extracted copy were deleted and are
> not in Git. The notes below describe what `scripts/extract_extra_datasets.py` builds if the
> recordings are downloaded again.

```
challenge2018/
  unlabeled_recordings/te03-NNNN.npz   SaO2 (%), ABD, CHEST, AIRFLOW (uV), ECG (mV), all 200 Hz
  records.csv                          hours, SaO2 validity, median SaO2, sex, age
```

These are Challenge **test** records: no apnea or arousal labels were released for them, so they
can only be used for unlabeled pretraining (plan: "optional SpO2 pretraining"). EEG/EOG/EMG were dropped.
Records whose `.mat` file was still incomplete when the script ran are skipped; re-run
`scripts/extract_extra_datasets.py` after downloads finish.

## 5. Reference tables (`reference/`) — from `little files/`

| File | Content |
|---|---|
| `mesa_variables_apnea_oxygen_hrv.csv` | 297 MESA variables on apnea indices, event counts and lengths, SpO2, signal quality, HRV, arousals; `event_type_focus` tags central (27), obstructive (48), hypopnea (43). Use it to pick the MESA fields to request for external validation. |
| `mesa_variables_all.csv`, `mesa_domains.csv`, `mesa_forms.csv` | full MESA data dictionary (v0.8.0) |
| `ppg_datasets_sleep_related.csv` | 136 sleep / SpO2 / apnea datasets from the chatppg index, flagged `has_ppg`, `has_spo2`, `has_resp_or_effort`, `mentions_apnea` |
| `ppg_datasets_with_ppg_and_apnea.csv` | the 9 that have PPG **and** mention apnea (e.g. CHAT, HomePAP, HeartBEAT, PVDOMICS, Cleveland Family Study, OSASUD); candidate external sets besides MESA/CPS. The `gated` column is as listed by chatppg; NSRR datasets still need a data access request. |
| `leaderboard_sleep_apnea.csv` | 58 published PPG sleep-apnea screening results, for comparing against your numbers |
