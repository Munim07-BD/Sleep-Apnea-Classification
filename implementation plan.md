# Implementation Plan: Sleep Apnea Respiratory Event Classification

**Goal:** classify suspected respiratory events as **obstructive (OA)**, **central (CA)**, **mixed (MA)** or **indeterminate** from wearable-type signals.
**Duration:** 16 weeks, team of 4. **Primary data:** OSASUD. **Status of output:** research classifier, not a diagnostic device.

Numeric thresholds and defaults below are starting proposals. Confirm them with the supervisor, and tune them only on training and validation patients.

---

## 1. Success criteria

| Level | Criterion |
|---|---|
| Minimum | Reproducible pipeline; E1–E3 reported with patient-wise validation, or a documented finding that the data cannot support three classes |
| Target | E3 beats the SpO₂-only baseline (E1) in macro-F1, with the patient-bootstrap 95% CI of the difference above zero; E1–E7 complete |
| Stretch | External test on MESA or CPS; Galaxy Watch feasibility recording |

## 2. Team and ownership

| Role | Owns | Backup |
|---|---|---|
| A: Data | Download, inspection, event table, quality control, external datasets | B |
| B: Signals | PPG processing, respiratory surrogates, features | A |
| C: ML | Splits, models, calibration, rejection, evaluation | D |
| D: Integration | Samsung liaison, access requests, ethics, Watch app, report | C |

## 3. Tech stack

- Python 3.11 with pinned versions in `requirements.txt`
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `torch`, `matplotlib`
- `pyedflib` / `wfdb` for external datasets
- `pytest`, Git, YAML configs, fixed random seeds

## 4. Repository layout

```text
apnea-events/
├── configs/            # one YAML per experiment (e1.yaml ... e7.yaml)
├── data/               # git-ignored: raw/ interim/ processed/
├── src/apnea/
│   ├── io/             # osasud.py, ucd.py, mesa.py -> common schema
│   ├── events.py       # per-second labels -> event table
│   ├── quality.py      # signal quality flags
│   ├── ppg.py          # filtering, pulse detection, surrogates
│   ├── features.py
│   ├── splits.py       # patient-wise folds, saved to disk
│   ├── models/         # baselines.py, gbm.py, cnn.py, distill.py
│   ├── reject.py       # calibration and indeterminate rule
│   └── evaluate.py
├── scripts/            # inspect_data, build_events, train, report
├── tests/
└── reports/
```

Never commit patient data. Load `dataset_OSAS.pickle` only from the official source, since opening a pickle file can run code. Convert it once to Parquet or NumPy.

## 5. Common data schema

Every dataset loader must produce these two tables, so later code does not depend on the source.

**Signals** (per patient): `patient_id`, `signal_name`, `fs_hz`, `start_time`, `values`

**Events:** `event_id`, `patient_id`, `type` (OA/CA/MA/HYP), `onset_s`, `offset_s`, `duration_s`, `quality_flags`, `dataset`

## 6. Phases

### Phase 0: Setup and access (Week 1)

| Task | Owner |
|---|---|
| Create repository, environment, test runner | C |
| Download OSASUD; record file checksum and licence terms | A |
| Submit MESA (NSRR) data request | D |
| Check CPS credentialing and training requirements | D |
| Send the Samsung R&D questions (project document, Section 11) | D |
| Ask the supervisor about ethics requirements for any new recording | D |

**Done when:** the data file opens on a team machine and access requests are sent.

### Phase 1: Data audit and go/no-go (Weeks 1–2)

1. List all columns, data types, label encodings and missing values. Do not assume label column names.
2. Confirm the sample count per row for each waveform.
3. Check time continuity for each patient.
4. Build the event table by merging consecutive seconds with the same label. Compare totals with the paper's per-patient table. Back-to-back events with no gap would merge, so inspect unusually long ones.
5. Report event counts by type and patient, duration distributions, and PPG and SpO₂ coverage.
6. Plot 20 random events of each type with PPG, SpO₂, airflow and effort. Verify that labels line up with the signals.

**Go/no-go (proposed):**

| Finding | Decision |
|---|---|
| CA and MA each have at least 100 usable events from at least 8 patients | Proceed with three classes |
| Only CA meets this | OA vs CA primary; MA reported descriptively |
| Neither meets this | Wait for or prioritise MESA; use OSASUD for pipeline work and OA vs non-obstructive only |

**Deliverable:** `reports/data_audit.md`

### Phase 2: Preprocessing pipeline (Weeks 3–4)

**Windows**

| Segment | Default |
|---|---|
| Baseline | 30 s before onset |
| Event | onset to offset |
| Recovery | 45 s after offset (test 30 and 60 s) |

Flag windows that overlap a neighbouring event, and report results with and without them.

**Quality control**

| Check | Starting rule |
|---|---|
| Missing PPG | more than 10% of the window |
| Flat or clipped PPG | more than 10% of the window |
| Invalid SpO₂ | outside 50–100%, treated as missing |
| Pulse detection | implausible pulse intervals (outside 0.33–2.0 s) in more than 20% of beats |

**PPG processing**

1. Pulse band: zero-phase band-pass, about 0.5–8 Hz. Keep a separate low-pass copy for baseline modulation.
2. Detect pulse peaks and troughs.
3. Derive three surrogates: baseline wander, pulse amplitude, pulse interval.
4. Interpolate each to 4 Hz and band-pass 0.1–0.5 Hz.
5. Normalise using unlabelled statistics only.

**Leakage rule:** compute heart rate from PPG. Do not use the monitor heart rate column unless its source is confirmed to be optical.

**Tests:** synthetic PPG with known pulse and breathing rates; event merging on hand-made label sequences; window boundaries at recording start and end.

**Done when:** one command rebuilds all processed data from the raw file.

### Phase 3: Features and baselines (Weeks 5–7)

| Group | Features |
|---|---|
| Respiratory | Range, IQR, variance, band power of each surrogate; event/baseline ratios; sliding 5, 7, 11 and 21 s windows |
| Within-event | Last half minus first half; slope of modulation strength |
| Oxygen | Desaturation depth, area, slope, delay to nadir, recovery rate |
| Cardiovascular | Pulse rate change, interval variability, post-event amplitude drop, pulse width and rise time |
| Context | Event duration (also run an ablation without it) |

**Models, in order:** majority class, SpO₂ logistic regression, random forest, LightGBM.

**Validation:** nested, patient-grouped cross-validation. Save fold assignments and reuse them for every experiment.

```python
from sklearn.model_selection import StratifiedGroupKFold

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for train, test in outer.split(X, y, groups=patient_id):
    assert set(patient_id[train]).isdisjoint(patient_id[test])
    # inner grouped CV on `train` only: tuning, calibration, threshold
```

Check that every training fold contains all classes. If not, reduce the number of folds or classes.

**Deliverable:** E1, E2, E3 results.

### Phase 4: Deep model, effort reference, sampling study (Weeks 8–10)

- **1D CNN:** inputs are PPG, the three surrogates and SpO₂ on a common time grid, with padding masks. Keep it small, since there are only 30 patients. Use dropout, weight decay, early stopping on validation patients, and 3 or more seeds.
- **E4:** add thoracic and abdominal movement to E3, using identical folds.
- **E5:** resample raw PPG from 80 to 25 Hz with anti-alias filtering (`scipy.signal.resample_poly(x, 5, 16)`), then rerun the whole pipeline including pulse detection.
- **E7:** OA vs CA with MA excluded, compared with the three-class result.
- **Optional:** teacher-student training. Effort signals are used only for the teacher and only on training patients.

**Done when:** one model is selected using inner-validation scores, not outer test scores.

### Phase 5: Calibration and indeterminate output (Weeks 11–12)

1. Calibrate probabilities (temperature scaling for the CNN, sigmoid calibration for tree models) on inner validation patients.
2. Apply the rule:

```python
def decide(probs, quality_ok, tau):
    if not quality_ok or probs.max() < tau:
        return "indeterminate"
    return ("OA", "CA", "MA")[probs.argmax()]
```

3. Choose `tau` for a target coverage (start at 80%).
4. Report risk-coverage curve, calibration error, coverage **per true class**, and the split between quality and low-confidence rejections.

**Deliverable:** E6 results.

### Phase 6: Generalisation (Weeks 13–14)

| Path | Condition | Work |
|---|---|---|
| External test | MESA or CPS access granted | Write loader, map labels, freeze model and threshold, evaluate once |
| Watch feasibility | Watch, SDK access and ethics approval available | Wear OS logger for PPG (25 Hz) and accelerometer; check signal quality and timing |
| Fallback | Neither available | Leave-one-patient-out sensitivity analysis and subgroup error analysis on OSASUD |

A Watch recording without simultaneous PSG shows signal feasibility only, not classification accuracy.

### Phase 7: Reporting (Weeks 15–16)

- Final report, figures, README with exact reproduction commands
- Demo: replay a de-identified or synthetic event and show class probabilities
- Limitations section: sample size, stroke population, finger PPG, expert event boundaries

## 7. Experiment matrix

| ID | Inputs / change | Classes | Phase |
|---|---|---|---|
| E1 | SpO₂ | OA, CA, MA | 3 |
| E2 | PPG | OA, CA, MA | 3 |
| E3 | PPG + SpO₂ | OA, CA, MA | 3 |
| E4 | E3 + thoracic and abdominal | OA, CA, MA | 4 |
| E5 | E3 at 25 Hz PPG | OA, CA, MA | 4 |
| E6 | E3 with rejection | + indeterminate | 5 |
| E7 | E3, binary | OA, CA | 4 |

## 8. Evaluation report (same for every experiment)

- Confusion matrix (counts and row-normalised)
- Sensitivity, precision, F1 per class; macro-F1; balanced accuracy
- 95% CI from bootstrap over patients
- Per-patient results
- Number of events excluded by quality control, by class
- Central apnea index error per patient (using expert event boundaries and available recording time; state this)
- Config file, Git commit and seed

## 9. Milestones

| Week | Milestone | Evidence |
|---|---|---|
| 2 | Go/no-go on class design | Data audit |
| 4 | Pipeline reproducible | Tests pass; one-command build |
| 7 | Baselines done | E1–E3 table |
| 10 | Model selected | E4, E5, E7 |
| 12 | Indeterminate rule fixed | E6 |
| 14 | Generalisation checked | External, Watch or fallback report |
| 16 | Submission | Report, code, demo |

## 10. Risks and triggers

| Risk | Trigger | Action |
|---|---|---|
| Too few CA/MA events | Phase 1 thresholds missed | Apply go/no-go table |
| Poor PPG quality | More than 40% of events rejected | Review rules on training patients; report loss |
| No gain over SpO₂ | E3 close to E1 | Report it; analyse E4 gap |
| Overfitting | Large train/validation gap | Simpler model, fewer features |
| MESA delayed | Not granted by week 10 | Fallback path |
| No Samsung data | No answer by week 8 | Keep claims to clinical finger PPG |

## 11. First-week checklist

- [ ] Repository and environment created
- [ ] OSASUD downloaded and licence checked
- [ ] MESA request submitted
- [ ] Samsung questions sent
- [ ] Column and label inspection script written
- [ ] Roles A–D assigned
