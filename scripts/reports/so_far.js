const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  ShadingType, BorderStyle, HeadingLevel, LevelFormat, ExternalHyperlink } = require("docx");
const OUT = process.argv[2];
const FONT = "Arial";
const REPO = "https://github.com/Munim07-BD/Sleep-Apnea-Classification";
const COLAB = "https://colab.research.google.com/github/Munim07-BD/Sleep-Apnea-Classification/blob/main/colab/osasud_two_stage_pipeline.ipynb";

const run = t => typeof t === "string" ? new TextRun(t) : t;
const p = (parts, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts, children: [].concat(parts).map(run) });
const b = t => new TextRun({ text: t, bold: true });
const code = t => new TextRun({ text: t, font: "Consolas", size: 20 });
const link = (t, url) => new ExternalHyperlink({ link: url, children: [new TextRun({ text: t, style: "Hyperlink" })] });
const bullet = (parts, level = 0) => p(parts, { numbering: { reference: "bul", level }, spacing: { after: 60 } });
const num = (parts, ref = "num") => p(parts, { numbering: { reference: ref, level: 0 }, spacing: { after: 60 } });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const caption = t => new Paragraph({ spacing: { before: 120, after: 80 }, keepNext: true, children: [new TextRun({ text: t, bold: true, size: 20 })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
const STATUS = { "Done": "E2EFDA", "Partly done": "FFF2CC", "Not started": "F8CBAD" };
function table(header, rows, widths, { center = [] } = {}) {
  const total = widths.reduce((a, c) => a + c, 0);
  const cell = (txt, i, head, last) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, margins: { top: 60, bottom: 60, left: 100, right: 100 },
    shading: head ? { type: ShadingType.CLEAR, fill: "1F3864", color: "auto" }
      : (STATUS[txt] ? { type: ShadingType.CLEAR, fill: STATUS[txt], color: "auto" } : undefined),
    children: [new Paragraph({ keepNext: !last, alignment: center.includes(i) ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [].concat(txt).map(t => typeof t === "string"
        ? new TextRun({ text: t, bold: head, size: 19, color: head ? "FFFFFF" : "000000", font: FONT }) : t) })],
  });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true, false)) }),
      ...rows.map((r, k) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, k === rows.length - 1)) }))] });
}
const c19 = t => new TextRun({ text: t, font: "Consolas", size: 18 });
const space = () => p("", { spacing: { after: 60 } });

const body = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("So Far Work Done")] }),
  p([new TextRun({ text: "Sleep apnea project: classifying suspected respiratory events as obstructive, central, mixed or indeterminate", color: "444444" })], { spacing: { after: 40 } }),
  p([new TextRun({ text: "Status as of 16 December 2026", color: "444444", size: 20 })], { spacing: { after: 240 } }),

  p(["This note is for anyone joining the project. It explains what the project is trying to do, what has been built so far, what the results are, and which pieces are still open, so you can pick a task and start. Everything is in the GitHub repository: ",
     link(REPO, REPO), "."]),

  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Summary")] }),
  bullet([b("Goal: "), "classify sleep apnea events as obstructive, central, mixed or indeterminate using only wearable-type signals (PPG and SpO\u2082)."]),
  bullet([b("Data: "), "OSASUD, 30 stroke-unit patients with expert-labelled events. Central and mixed apneas have enough usable events for three classes."]),
  bullet([b("Built: "), "data audit, preprocessing, and a two-stage pipeline in one Colab notebook. Stage 1 finds events; Stage 2 types them, with an indeterminate answer when unsure."]),
  bullet([b("Results: "), "Stage 1 finds 66% of events and the estimated AHI tracks the expert's (r = 0.84). Typing accuracy is 65% (balanced accuracy 0.52). Central-apnea typing was improved (central apnea index r = 0.69, was 0.51) but central apneas remain the hardest class. PPG and SpO\u2082 together type better than either alone, but with 30 patients the gain is not yet statistically clear. Deep networks (M3\u2013M6) type worse than the feature model, and the phase-aware M6 did not raise mixed-apnea recall. Combining gradient boosting with M6 (M7) gives at most a small, unproven gain. As an upper bound, a 1-D CNN given the lab channels (airflow, belts, snoring, position, SpO\u2082; not wearable) types 87.7% of the apneas correctly (95% CI 84.8\u201391.5%), against 67% with PPG and SpO\u2082 (section 14)."]),
  bullet([b("Next: "), "improve central-apnea typing, find out why SpO\u2082 alone finds more mixed apneas, find ways to cope with only 405 mixed apneas, and get calibrated probabilities (Section 8). The planned OSASUD experiments are done; the external-dataset test needs data access."]),
  h1("1. The project in short"),
  p(["Sleep apnea events are pauses or reductions in breathing during sleep. A sleep lab tells their type apart with chest and abdominal belts that measure breathing effort:"]),
  bullet([b("Obstructive apnea (OA): "), "the airway is blocked but the person keeps trying to breathe."]),
  bullet([b("Central apnea (CA): "), "the brain stops sending the signal to breathe, so there is no breathing effort."]),
  bullet([b("Mixed apnea (MA): "), "starts as central and ends as obstructive."]),
  p(["Our goal is to tell these types apart using only signals a wearable (a smart ring or watch) can record: ",
     b("PPG"), " (the optical pulse signal) and ", b("SpO\u2082"), " (blood oxygen). When the signal is too poor or the model is unsure, it should answer ",
     b("indeterminate"), " instead of guessing."]),
  p(["We follow the two-stage design proposed in ", b("samsung.pdf"), ":"]),
  num([b("Stage 1, detection: "), "find probable apnea/hypopnea events in the night using breathing-related changes in the PPG, SpO\u2082 drops and the pulse response."]),
  num([b("Stage 2, typing: "), "for each detected event, decide OA, CA, MA or indeterminate. The idea: if the breathing rhythm still shows in the PPG during the event, the person is still trying to breathe (obstructive); if it disappears, there is no effort (central)."]),

  h1("2. Read these first"),
  table(["File in the repo", "What it is"],
    [["Project goal.docx", "Project description: aims, scope, target sensors"],
     ["implementation plan.md", "16-week plan: phases, experiments E1\u2013E7, team roles, rules (e.g. never commit patient data)"],
     ["samsung.pdf", "The two-stage approach we implement (detection, then typing)"],
     ["Osasud.pdf", "Paper describing our dataset (Bernardini et al., Scientific Data, 2022)"],
     ["Reference Paper 1.pdf", "Massie et al. 2023: getting breathing effort from PPG"],
     ["preprocess_dataset.ipynb", "The dataset authors' own preprocessing notebook"],
     ["colab/osasud_two_stage_pipeline.ipynb", "Our main notebook: the full two-stage pipeline and results"],
     ["reports/Sleep_Apnea_Classification_Results.docx", "Dataset, model and full result tables (same numbers as reports/outcome_results.txt)"]],
    [3400, 5626]),

  h1("3. Data"),
  h2("3.1 Main dataset: OSASUD"),
  bullet(["30 patients from the stroke unit of Udine University Hospital, Italy, each recorded for one night (961,357 seconds in total)."]),
  bullet(["One row per second. A sleep expert labelled every second from polysomnography in the ", code("event"), " column: NONE, HYPOPNEA, APNEA-OBSTRUCTIVE, APNEA-CENTRAL or APNEA-MIXED."]),
  bullet(["We use only the finger PPG (", code("signal_pleth"), ", 80 Hz) and SpO\u2082 (1 Hz) as inputs. ECG and the sleep-lab channels are in the file but are not used as inputs."]),
  bullet(["The ", code("anomaly"), " column is just \u201cevent is not NONE\u201d, so it cannot tell types apart and is not used for typing."]),
  caption("Events in OSASUD"),
  table(["Event type", "Expert events", "With usable PPG and SpO\u2082", "Patients"],
    [["Obstructive apnea", "2,033", "1,814", "27"], ["Central apnea", "588", "553", "24"],
     ["Mixed apnea", "426", "405", "15"], ["Hypopnea", "3,561", "not typed", "30"]],
    [2826, 2000, 2700, 1500], { center: [1, 2, 3] }),
  p(["\u201cUsable\u201d means the PPG and SpO\u2082 pass quality checks (not missing, flat, clipped or with implausible pulse) from 30 s before the event to 45 s after it. Central and mixed apneas each have more than 100 usable events from at least 8 patients, so the plan's go/no-go check for three classes passed."], { spacing: { before: 120, after: 120 } }),
  h2("3.2 Other datasets"),
  bullet(["UCD sleep apnea database, Apnea-ECG and the simulated-apnoea dataset were downloaded and extracted into ", code("extracted_data/"), ". They are not used in any model yet."]),
  bullet(["PhysioNet Challenge 2018 was dropped (266 GB, removed from the repo)."]),
  h2("3.3 Getting the data"),
  bullet(["The OSASUD file (", code("dataset_OSAS.pickle"), ", 3.3 GB) is in the repo as six compressed parts in ", code("dataset_OSAS_parts/"), ". Run ",
          code("python dataset_OSAS_parts/restore.py"), " to rebuild it; it checks the SHA-256 checksum."]),
  bullet(["Always load it with ", code("scripts/safe_pickle.py"), ". A normal pickle load can run arbitrary code; ours only allows pandas/numpy objects."]),

  h1("4. What has been done"),
  table(["#", "Work", "Where", "Status"],
    [["1", "Research plan, dataset download guide and extraction scripts", ["implementation plan.md, README.md, ", c19("scripts/")], "Done"],
     ["2", "Data audit (plan Phase 1): columns, labels, missing values, time gaps, event counts, plots of example events, go/no-go", ["osasud_pipeline/reports/data_audit.md"], "Done"],
     ["3", "Preprocessing (plan Phase 2): event table, quality control, PPG beat detection, three breathing signals derived from PPG, patient-wise folds", [c19("osasud_pipeline/scripts/"), " (run_all.py)"], "Done"],
     ["4", "Extracted data, the OSASUD file (split into parts) and the OSASUD paper pushed to GitHub", [c19("extracted_data/"), ", ", c19("dataset_OSAS_parts/")], "Done"],
     ["5", "Stage 1: event detector that scores every second of the night", "Colab notebook, sections 5 and 8.1", "Done"],
     ["6", "Stage 2: event typing OA/CA/MA with an indeterminate output", "Colab notebook, sections 6 and 8.2", "Done"],
     ["7", "Both stages joined into one Colab notebook, in samsung.pdf's order, with three ways of joining them (variants A, B, C)", "colab/osasud_two_stage_pipeline.ipynb", "Done"],
     ["8", "Night-level summary: events per hour (AHI, obstructive/central/mixed apnea index) compared with the expert", "Colab notebook, section 9", "Done"],
     ["9", "Result reports", [c19("reports/")], "Done"],
     ["10", "Better central-apnea typing: Stage 2 trained on Stage 1's detections, plus flatness, persistence and periodic-breathing features", "Colab notebook, sections 6, 7 and 10", "Done"],
     ["11", "Plan model comparison: M1 Random Forest vs M2 gradient boosting, with and without the phase-thirds features (Table 12 of the results report). Neither change is used in the main pipeline, because both made it worse", "Colab notebook, section 8.4", "Done"],
     ["12", "Signal baselines E1 (SpO\u2082 only) and E2 (PPG only) against E3 (both), with patient-bootstrap confidence intervals", "Colab notebook, section 8.5", "Done"],
     ["13", "E7: obstructive vs central only, mixed apneas left out, compared with the three-class model", "Colab notebook, section 8.6", "Done"],
     ["14", "Deep models from the OSASUD Classification Plan: M3 1D CNN, M4 CNN-BiLSTM, M5 with attention, M6 phase-aware, plus a control (M5 told only where the event is). Main comparison M5 vs M6 with patient-bootstrap confidence intervals (Table 15 of the results report)", "Colab notebook, section 8.7", "Done"],
     ["15", "M7 from the OSASUD Classification Plan: gradient boosting + M6 with probabilities averaged, a calibration check, and patient-bootstrap confidence intervals (Table 16 of the results report)", "Colab notebook, section 8.8", "Done"],
     ["16", "Optuna tuning from the OSASUD Classification Plan: M2, M5, M6 and the control, one study per fold on that fold's validation patients, then the main comparison and M7 repeated with the tuned settings (Table 17 of the results report)", "Colab notebook, section 8.9", "Done"],
     ["17", "E5 from the implementation plan: PPG resampled from 80 to 25 Hz (a watch's rate), then pulse detection, quality checks, both stages and the night indices run again and compared with 80 Hz (Tables 18 and 19 of the results report)", "Colab notebook, section 10", "Done"],
     ["18", "E4 from the implementation plan: the chest and abdominal effort belts added to PPG + SpO\u2082 as an upper bound (not a wearable signal), on the same apneas and folds (Table 20 of the results report)", "Colab notebook, section 11", "Done"],
     ["19", "Remaining items of the OSASUD Classification Plan: pulse-rate variability and pulse shape, patient balancing, coverage per type, and variation across patients including M6 vs M5 for mixed apneas (Table 21 of the results report)", "Colab notebook, section 12", "Done"],
     ["20", "Three further samsung.pdf checks: whole-night oxygen desaturation index as an input, the UCD database with SpO\u2082 only (within UCD and trained on OSASUD), and PPG-derived respiration on the simulated apnoea dataset (Tables 22 and 23 of the results report)", "Colab notebook, section 13", "Done"],
     ["21", "Lab channels as an upper bound (not wearable): gradient boosting on airflow, belt, snoring, position and SpO\u2082 features, and a 1-D CNN on the raw lab signals, on the same apneas and folds (Table 24 of the results report)", "Colab notebook, section 14", "Done"]],
    [500, 4326, 2700, 1500], { center: [0, 3] }),

  h1("5. How the pipeline works"),
  p(["All pipeline models are scikit-learn ", b("HistGradientBoostingClassifier"), " (gradient-boosted decision trees) on hand-made physiological features. The deep models M3\u2013M6 (PyTorch, notebook section 8.7) were compared separately and are not used in the pipeline. A Random Forest was compared in notebook section 8.4 but is not used in the pipeline."]),
  table(["Part", "What it does"],
    [["Stage 1 detector", "Scores each second for \u201cinside an event\u201d using 19 features: breathing rhythm in the PPG, SpO\u2082 drops and slopes, pulse-rate rise, pulse-amplitude drop. High-scoring seconds are joined into events (events shorter than 10 s are dropped)."],
     ["Stage 2 typer", "For each event, compares the event with the 30 s before it: breathing rhythm during, late vs early half, and after; pulse changes; SpO\u2082 drop, timing and recovery; plus flatness against the whole night, persistence across the PPG breathing signals and periodic breathing in the \u00b15 min around it. Trained on the training patients\u2019 own Stage 1 detections. Outputs P(OA), P(CA), P(MA)."],
     ["Indeterminate rule", "Answers indeterminate if signal quality fails or the highest probability is below a threshold chosen on training patients."],
     ["Not-an-apnea gate", "Only in variant C: removes detections that are probably not apneas (hypopneas, false alarms) while keeping at least 90% of central apneas."]],
    [2200, 6826]),
  space(),
  p([b("Variants compared: "), "A = samsung.pdf design (every detection is typed as an apnea); B = Stage 2 may also answer \u201cnot an apnea\u201d; C = gate first, then A's typing."]),
  p([b("Validation: "), "5-fold cross-validation split by patient (no patient is in both training and test). Every threshold is chosen on training patients only. All results are on unseen patients."]),

  h1("6. Results so far"),
  table(["What", "Result"],
    [["Stage 1: events found (sensitivity)", "66% of expert events (OA 64%, CA 71%, MA 80%, hypopnea 65%)"],
     ["Stage 1: detections that are real events (precision)", "57%"],
     ["Estimated vs expert AHI, per patient", "correlation r = 0.84"],
     ["Stage 2 on expert-marked apneas", "88% get a type; macro-F1 0.51"],
     ["Deep models M3\u2013M6 on the same apneas", "macro-F1 0.43\u20130.47, all below the feature model (0.51)"],
     ["M6 (phase-aware) vs M5", "Mixed-apnea recall 0.38 vs 0.49 (lower), false mixed calls 368 vs 526 (fewer)"],
     ["M7 = M2 + M6 (probabilities averaged)", "macro-F1 0.52 vs 0.51 for M2 alone; the difference is not significant"],
     ["After Optuna tuning", "Tuned M7 macro-F1 0.53 (best so far, gain over tuned M2 not significant); tuned M6 finds as many mixed apneas as M5 (0.35 vs 0.32) with fewer false mixed calls (300 vs 406)"],
     ["PPG at 25 Hz instead of 80 Hz (E5)", "Typing the same apneas unchanged (balanced accuracy 0.50 vs 0.50); in the whole pipeline 68% of detected apneas typed instead of 79%; AHI r 0.85"],
     ["With the effort belts added (E4, upper bound)", "Balanced accuracy 0.66 vs 0.50; central recall 0.73 vs 0.34; mixed recall 0.37 vs 0.30 (not significant)"],
     ["Lab channels: airflow, belts, snoring, position, SpO\u2082 (section 14, upper bound)", "1-D CNN accuracy 87.7% (95% CI 84.8\u201391.5%), balanced accuracy 0.83; recall OA 0.92, CA 0.84, MA 0.72; gradient boosting 83.4%"],
     ["Pulse-rate variability, pulse shape, patient balancing (section 12)", "No gain (balanced accuracy 0.50 vs 0.50 for both); central and mixed apneas are withheld as indeterminate more often (69% typed vs 83% of obstructive)"],
     ["Trained on OSASUD, tested on UCD (SpO\u2082 only)", "Does not transfer: balanced accuracy 0.37 (chance 0.33); within UCD 0.46"],
     ["PPG-derived respiration, simulated breath holds", "Breathing rate within 0.23 breaths/min; breath holds detected only weakly (AUROC 0.71)"],
     ["Full pipeline, variant C", "79% of detected apneas typed; accuracy 65% (always guessing obstructive: 59%); balanced accuracy 0.52; macro-F1 0.53"],
     ["Mixed apnea index vs expert", "r = 0.76"],
     ["Central apnea index vs expert", "r = 0.69 (variant C); 1 of 4 patients with \u2265 5 central apneas/h flagged, 1 false flag"]],
    [3900, 5126]),
  space(),
  p([b("Main weakness: "), "central apneas are still the hardest class: in variant C, 110 of 370 detected central apneas come out as central (before the improvement: 19), and 138 are still typed obstructive. Hypopneas are also hard to separate from apneas with PPG and SpO\u2082 alone. Full tables are in ",
     code("reports/Sleep_Apnea_Classification_Results.docx"), "."]),

  h1("7. Where we are against the plan"),
  table(["Plan item", "Status", "Notes"],
    [["Phase 1: data audit, go/no-go", "Done", "Three classes: GO"],
     ["Phase 2: preprocessing pipeline", "Done", "No automated tests yet"],
     ["E1: SpO\u2082 only baseline", "Done", "Both signals best (macro-F1 0.51 vs 0.46), but the 95% interval includes zero"],
     ["E2: PPG only", "Done", "Macro-F1 0.49; central-apnea recall comes from PPG, mixed from SpO\u2082"],
     ["E3: PPG + SpO\u2082", "Done", "Stage 2 on expert-marked apneas"],
     ["M1 Random Forest vs M2 gradient boosting", "Done", "Similar balanced accuracy (0.51 vs 0.50); RF's higher accuracy comes from answering obstructive more often"],
     ["Phase-thirds features (mixed apnea)", "Done", "Did not raise mixed-apnea recall; not used in the main pipeline"],
     ["E4: add chest/abdomen effort belts (upper bound)", "Done", "Section 11. Central recall 0.73 vs 0.34; mixed apneas stay hard even with the belts"],
     ["E5: PPG resampled to 25 Hz (watch rate)", "Done", "Section 10. Typing unchanged; in the whole pipeline more detections are left indeterminate (68% typed instead of 79%)"],
     ["E6: indeterminate output", "Partly done", "Rule works; calibration tried in section 8.8 (temperature and Platt scaling) did not carry over to new patients; risk-coverage curve missing"],
     ["E7: OA vs CA only", "Done", "Barely better than the 3-class model (balanced accuracy 0.65 vs 0.64); OA vs CA itself is hard"],
     ["Patient-bootstrap confidence intervals", "Partly done", "Done for E1/E2, E7, the deep models, M7, Optuna, E5, E4, the remaining plan items, the samsung.pdf checks and the lab channels (notebook sections 8.5\u20138.9 and 10\u201314); still missing for the main results"],
     ["Deep models M3\u2013M6 (OSASUD Classification Plan: 1D CNN, CNN-BiLSTM, attention, phase-aware M6)", "Done", "All below gradient boosting. M6 did not raise mixed recall over M5; it makes fewer false mixed calls, as does M5 told only where the event is"],
     ["M7: gradient boosting + M6 ensemble", "Done", "Macro-F1 0.52 vs 0.51 for gradient boosting alone, not significant; calibration did not carry over to new patients"],
     ["Optuna tuning", "Done", "Section 8.9. Small gains on test patients (deep models +0.01\u20130.04 macro-F1, M2 none); the best settings differ between folds"],
     ["Pulse-rate variability and pulse shape (plan section 4)", "Done", "Section 12. No gain (balanced accuracy \u22120.002, CI \u22120.018 to +0.009); mixed recall slightly lower"],
     ["Patient balancing (plan section 7)", "Done", "Section 12. No gain with full or square-root weighting; mixed recall slightly lower"],
     ["Coverage per type (plan section 8)", "Done", "Section 12. 83% of obstructive, 69% of central and 69% of mixed apneas get a type"],
     ["Variation across patients (plan, closing paragraph)", "Done", "Section 12. Median recall 0.88 obstructive, 0.24 central, 0.13 mixed; M6 beats M5 on mixed recall in only 1\u20132 of 9 patients"],
     ["samsung.pdf: whole-night ODI, UCD (SpO\u2082 only), simulated apnoea", "Done", "Section 13. ODI as an input slightly hurts; OSASUD-trained SpO\u2082 typing does not transfer to UCD; PPG breathing rate good, breath-hold detection weak"],
     ["External dataset / Galaxy Watch test", "Partly done", "UCD (SpO\u2082 only, no PPG) tested in section 13; MESA needs NSRR access; no Galaxy Watch data"]],
    [3500, 1400, 4126], { center: [1] }),

  h1("8. Where you can help"),
  p("Any of these can be done independently. Each starts from the current Colab notebook."),
  num([b("Central-apnea typing (most important). "), "Already done: training on Stage 1's detections and flatness, persistence and periodic-breathing features. Next ideas: check whether the periodic-breathing features only recognise a few patients (leave-one-patient-out), or feed the central-apnea features into a deep model (the 1D CNN alone, M3, did worse; section 8.7). Random Forest and the phase-thirds features were tried and did not help (notebook section 8.4)."], "num2"),
  num([b("Mixed apneas. "), "SpO\u2082 alone finds more mixed apneas than both signals together (section 8.5). Find out which SpO\u2082 features do this and why the combined model loses them."], "num2"),
  num([b("Deep models (M3\u2013M6 done, notebook section 8.7). "), "They are below the feature model and vary a lot between seeds (mixed recall 0.33\u20130.57 for M5). The M7 ensemble with gradient boosting (section 8.8) gives at most a small, unproven gain. Optuna tuning (section 8.9) added only 0.01\u20130.04 macro-F1. Next ideas: ways to cope with only 405 mixed apneas (pretraining on more nights, stronger augmentation)."], "num2"),
  num([b("Indeterminate thresholds at 25 Hz. "), "E5 (section 10) showed 25 Hz PPG types as well as 80 Hz, but the whole pipeline leaves more detections indeterminate. Find out why the thresholds move and whether a threshold chosen on validation patients fixes it."], "num2"),
  num([b("Calibration and confidence intervals. "), "All models are badly overconfident on new patients; temperature and Platt scaling fitted on validation patients did not fix it (section 8.8). Try calibrating on more patients (for example out-of-fold over all training patients), plot the risk-coverage curve for the indeterminate rule, add patient-bootstrap 95% confidence intervals to the main results."], "num2"),
  num([b("Engineering. "), "A requirements.txt with pinned versions and a few tests for the event and quality-check code."], "num2"),

  h1("9. How to start"),
  num(["Open the notebook in Colab: ", link("osasud_two_stage_pipeline.ipynb", COLAB), ". Choose Runtime \u2192 Run all. The first cell downloads the data parts from GitHub and rebuilds the dataset."], "num3"),
  num(["Or work locally: clone the repo, install ", code("numpy pandas scipy scikit-learn matplotlib"), ", run ", code("python dataset_OSAS_parts/restore.py"), "."], "num3"),
  num(["Sections 8.7\u20138.9 (deep models, M7, Optuna) need PyTorch and a GPU; the whole notebook took about 2.5 hours on a laptop GPU, 1.5 of them for Optuna. Optuna is installed automatically if missing. In Colab choose Runtime \u2192 Change runtime type \u2192 GPU; without a GPU these sections are skipped."], "num3"),
  num(["Read sections 1\u20134 of the notebook to see how events, quality checks and folds are built before changing a model."], "num3"),
  num(["Work on your own Git branch and open a pull request when you are ready."], "num3"),
  h2("Rules to keep"),
  bullet(["Never commit patient data or the ", code("outputs/"), " folder (it is git-ignored)."]),
  bullet(["Always split by patient and keep the notebook's fixed folds (seed 42; written to ", code("outputs/two_stage/folds.csv"), " when you run it), so results stay comparable."]),
  bullet(["Choose thresholds and settings on training patients only, never on test patients."]),
  bullet(["Load the dataset only through ", code("safe_pickle.py"), "."]),

  h1("10. Short glossary"),
  table(["Term", "Meaning"],
    [["PPG", "Photoplethysmography: optical pulse signal from a finger, wrist or ring sensor"],
     ["SpO\u2082", "Blood oxygen saturation (%)"],
     ["Hypopnea", "Partial reduction in breathing (not typed in this project)"],
     ["AHI", "Apnea-hypopnea index: events per hour of sleep"],
     ["OAI / CAI / MAI", "Obstructive / central / mixed apnea events per hour"],
     ["Macro-F1", "Average F1 score over the classes, so rare classes count as much as common ones"],
     ["Sensitivity / precision", "Share of true events found / share of detections that are real"]],
    [2400, 6626]),
];

const bulletLv = { level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } };
const numLv = { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } };
const doc = new Document({
  title: "So Far Work Done",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 40, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [bulletLv] }, { reference: "num", levels: [numLv] }, { reference: "num2", levels: [numLv] }, { reference: "num3", levels: [numLv] }] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } }, children: body }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
