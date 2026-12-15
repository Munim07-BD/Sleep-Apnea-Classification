const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  ShadingType, BorderStyle, HeadingLevel, LevelFormat, ExternalHyperlink } = require("docx");

const R = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const OUT = process.argv[3];
const FONT = "Arial", W = 9026; // A4 width minus 1" margins (DXA)
const pct = x => (100 * x).toFixed(1) + "%", f2 = x => x.toFixed(2), f3 = x => x.toFixed(3);
const n = x => x.toLocaleString("en-US");

const p = (text, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts,
  children: (Array.isArray(text) ? text : [text]).map(t => typeof t === "string" ? new TextRun(t) : t) });
const b = t => new TextRun({ text: t, bold: true });
const bullet = (parts) => p(parts, { numbering: { reference: "bul", level: 0 }, spacing: { after: 60 } });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const caption = t => new Paragraph({ spacing: { before: 160, after: 80 }, keepNext: true,
  children: [new TextRun({ text: t, bold: true, size: 20 })] });
const note = t => new Paragraph({ spacing: { before: 60, after: 200 }, children: [new TextRun({ text: t, italics: true, size: 18, color: "555555" })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, { firstColLeft = true, highlightCol = -1 } = {}) {
  const total = widths.reduce((a, c) => a + c, 0);
  const cell = (txt, i, head, last) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    shading: head ? { type: ShadingType.CLEAR, fill: "1F3864", color: "auto" }
      : (i === highlightCol ? { type: ShadingType.CLEAR, fill: "E2EFDA", color: "auto" } : undefined),
    children: [new Paragraph({ keepNext: !last, alignment: (i === 0 && firstColLeft) ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(txt), bold: head, size: 19, color: head ? "FFFFFF" : "000000", font: FONT })] })],
  });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true)) }),
           ...rows.map((r, k) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, k === rows.length - 1)) }))] });
}

const S = R.summ, PC = R.perclass, V = ["A", "B", "C"];
const C = ["OA", "CA", "MA"], ROWS = ["OA", "CA", "MA", "HYP", "NONE"];

const body = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Classifying Suspected Sleep Respiratory Events from Wearable Signals")] }),
  p([new TextRun({ text: "Obstructive, central, mixed or indeterminate apnea from PPG and SpO\u2082: dataset, model and results", color: "444444" })], { spacing: { after: 240 } }),

  h1("1. Dataset"),
  p([b("OSASUD"), " (Obstructive Sleep Apnea Stroke Unit Dataset; Bernardini et al., ",
     new TextRun({ text: "Scientific Data", italics: true }), " 9:177, 2022, doi:10.1038/s41597-022-01272-y)."]),
  bullet(["30 patients admitted to the stroke unit of Udine University Hospital, Italy, recorded overnight. Exclusion criteria were minimal, so the data are noisy and many patients have comorbidities."]),
  bullet(["961,357 seconds of recording in total. Each second carries the vital signs and the sleep expert\u2019s annotation from polysomnography (PSG)."]),
  bullet([b("Signals used: "), "only finger photoplethysmography (PPG, 80 Hz) and oxygen saturation (SpO\u2082, 1 Hz), the two signals a wrist or finger wearable can record. ECG and PSG channels were not used as inputs, except in two upper-bound checks: the effort belts in E4 (Table 20) and the lab channels in Table 24."]),
  bullet([b("Label: "), "the ", new TextRun({ text: "event", italics: true }), " column (obstructive, central or mixed apnea, hypopnea, or none). The ",
          new TextRun({ text: "anomaly", italics: true }), " column was not used for typing because it merges all event types into yes/no."]),
  bullet([b("Usable events: "), "an apnea was typed only if PPG and SpO\u2082 passed quality checks (missing, flat, clipped or implausible pulse) over 30 s before the event, the event itself and 45 s after it."]),
  caption("Table 1. Expert-scored events and events with usable PPG and SpO\u2082"),
  table(["Event type", "Expert events", "Usable for typing", "Patients with the event"],
    [["Obstructive apnea (OA)", "2,033", "1,814", "27"], ["Central apnea (CA)", "588", "553", "24"],
     ["Mixed apnea (MA)", "426", "405", "15"], ["Hypopnea", "3,561", "not typed", "30"]],
    [3026, 2000, 2000, 2000]),
  note("Validation: 5-fold patient-wise cross-validation (StratifiedGroupKFold, seed 42). No patient appears in both training and test data, and every threshold was chosen on training patients only. All results below are on held-out patients."),

  h1("2. Model"),
  p("The pipeline follows the two stages described in samsung.pdf: first find a probable breathing event, then decide what type it is. Each stage is a gradient-boosted decision-tree classifier (scikit-learn HistGradientBoostingClassifier) on hand-crafted physiological features."),
  caption("Table 2. Components of the classification pipeline"),
  table(["Component", "Model", "Input features", "Output"],
    [["Stage 1: event detection", "HistGradientBoosting (200 trees), one prediction per second",
      "19 features: respiratory modulation of PPG amplitude, pulse interval and baseline; SpO\u2082 drop and slope; pulse-rate rise and pulse-amplitude drop; signal availability",
      "Probable apnea/hypopnea events (probabilities smoothed, merged, events < 10 s dropped)"],
     ["Stage 2: event typing", "HistGradientBoosting (300 trees, balanced class weights), trained on the training patients' own Stage 1 detections",
      "Per event vs its own 30 s baseline: respiratory modulation during, late vs early, and recovery; pulse-rate and amplitude change; SpO\u2082 drop, timing, slope and recovery. For central apneas: modulation vs the whole night, persistence across the three PPG breathing signals, periodic breathing in the \u00b15 min around the event",
      "P(OA), P(CA), P(MA) and a type"],
     ["Not-an-apnea gate (variant C)", "HistGradientBoosting, classes weighted equally",
      "Stage 2 features + Stage 1 peak and mean probability over the event",
      "Apnea / not an apnea; threshold keeps \u2265 90% of central apneas"],
     ["Indeterminate output", "Rule on top of Stage 2",
      "Signal quality checks and the highest class probability",
      "INDETERMINATE when quality fails or confidence is below a threshold tuned on training patients"]],
    [1800, 2100, 3126, 2000]),
  p([b("Physiological idea (samsung.pdf): "), "if breathing-driven modulation of the PPG persists during the event, the airway is blocked while the patient keeps trying to breathe (obstructive). If it disappears, there is no breathing effort (central). No effort first and effort later means mixed."], { spacing: { before: 160, after: 120 } }),
  p([b("Three ways of joining the stages were compared:")]),
  bullet([b("Variant A "), "(samsung.pdf design): every Stage 1 detection is a suspected apnea and is typed OA, CA or MA."]),
  bullet([b("Variant B: "), "Stage 2 can also answer NOT_APNEA (4-class model trained on Stage 1 detections)."]),
  bullet([b("Variant C: "), "a not-an-apnea gate, tuned to keep at least 90% of central apneas, then variant A typing."]),

  h1("3. Results"),
  caption("Table 3. Stage 1: event detection (held-out patients)"),
  table(["Metric", "Value"],
    [["Per-second AUROC", "0.810"], ["Event-level sensitivity", "0.664 (4,387 of 6,608 expert events found)"],
     ["Event-level precision", "0.570 (3,771 of 6,615 detections overlap an expert event)"], ["Event-level F1", "0.613"],
     ["Sensitivity by type", "OA 0.641 | CA 0.714 | MA 0.803 | Hypopnea 0.652"],
     ["Detection threshold per fold", "0.200, 0.200, 0.175, 0.200, 0.175"]], [3200, 5826]),
  caption("Table 4. Stage 2 alone: typing expert-marked apneas"),
  table(["Metric", "Value"],
    [["Apneas given a type (not indeterminate)", "88.3% of 2,772 usable apneas"], ["Macro-F1 on typed apneas", "0.507"]], [4513, 4513]),
  caption("Table 5. Full pipeline (Stage 1 \u2192 Stage 2) by variant"),
  table(["Metric", "A", "B", "C"],
    [["Detected apneas given a type (of 1,780)", ...V.map(v => pct(S[v].typed))],
     ["Macro-F1 on typed apneas", ...V.map(v => f3(S[v].f1))],
     ["Accuracy on typed apneas", ...V.map(v => pct(S[v].acc))],
     ["  Always answering obstructive", ...V.map(v => pct(S[v].always_oa))],
     ["Balanced accuracy (chance 0.333)", ...V.map(v => f3(S[v].bal))],
     ["Apneas detected and correctly typed (of 3,047)", ...V.map(v => pct(S[v].correct))],
     ["Hypopneas/false alarms kept out (of 4,835)", ...V.map(v => pct(S[v].kept_out))],
     ["Apnea calls that are hypopneas/false alarms", ...V.map(v => `${n(S[v].false_calls)} / ${n(S[v].n_calls)}`)],
     ["Central apneas correctly typed CA", ...V.map(v => S[v].ca_ok)]],
    [4226, 1600, 1600, 1600], { highlightCol: 3 }),
  caption("Table 6. Per-class results on typed, detected apneas (precision / recall / F1)"),
  table(["Class", "Variant A", "Variant B", "Variant C"],
    C.map(c => [c, ...V.map(v => `${f2(PC[v][c].precision)} / ${f2(PC[v][c].recall)} / ${f2(PC[v][c].f1)}`)]),
    [1526, 2500, 2500, 2500]),
  caption("Table 7. Variant C: share of detections passed by the not-an-apnea gate"),
  table(["Detection is really", "Detections", "Passed", "Share passed"],
    ROWS.map(r => [r === "HYP" ? "Hypopnea" : r === "NONE" ? "No event (false alarm)" : r,
                   n(R.gate[r][0]), n(R.gate[r][1]), pct(R.gate[r][2])]), [3026, 2000, 2000, 2000]),
  note("Gate threshold per fold: 0.19, 0.20, 0.15, 0.13, 0.25."),
];

const xtCols = ["Truth","OA", "CA", "MA", "NOT_APNEA", "IND (quality)", "IND (low conf.)"];
V.forEach((v, k) => {
  body.push(caption(`Table ${8 + k}. Confusion table, variant ${v} (rows = what the detection really is)`));
  body.push(table(xtCols, ROWS.map((r, i) => [r, ...R.xt[v][i].map(n)]), [1826, 1100, 1100, 1100, 1300, 1300, 1300]));
});

const NL = Object.fromEntries(R.night.map(([k, vals]) => [k, vals]));
const rm = ([r, m]) => `${f2(r)} / ${m.toFixed(1)}`;
body.push(
  caption("Table 11. Night-level indices vs expert (30 patients; Pearson r / mean absolute error, events per hour)"),
  table(["Index", "Variant A", "Variant B", "Variant C"],
    [["AHI (Stage 1)", rm(NL["AHI (Stage 1)"][0]), "same", "same"],
     ["ODI3 (oximetry baseline)", rm(NL["ODI3 (baseline)"][0]), "same", "same"],
     ["Obstructive apnea index (OAI)", ...NL["OAI"].map(rm)],
     ["Central apnea index (CAI)", ...NL["CAI"].map(rm)],
     ["Mixed apnea index (MAI)", ...NL["MAI"].map(rm)],
     ["CAI \u2265 5/h: positives found (of 4) / false positives", ...V.map(v => `${R.cai[v][0]} / ${R.cai[v][1]}`)]],
    [3626, 1800, 1800, 1800]),
  note("AHI = apnea-hypopnea index; ODI3 = 3% oxygen desaturation index. AHI and ODI3 do not depend on the variant."),

  caption("Table 12. Model comparison on the 2,772 usable expert-marked apneas (OSASUD Classification Plan: M1 vs M2, phase thirds)"),
  table(["Model", "Features", "Accuracy", "Balanced acc.", "Macro-F1", "Recall OA", "Recall CA", "Recall MA", "Coverage*"],
    R.mc.map(q => [q.model.replace("M2 gradient boosting", "M2 Gradient boosting"), q.features, pct(q.accuracy), f3(q["balanced accuracy"]), f3(q["macro-F1"]),
                   f2(q["recall OA"]), f2(q["recall CA"]), f2(q["recall MA"]), pct(q["coverage (with indeterminate)"])]),
    [1500, 1326, 900, 900, 900, 900, 900, 900, 800]),
  note("Same 5 patient folds; every apnea gets a subtype except in the coverage column (*share typed when indeterminate is allowed). Always answering obstructive: accuracy 65.4%, balanced accuracy 0.333. The plan's target is \u2265 80% on every metric."),
  caption("Table 13. Signal baselines E1 and E2 on the same apneas, folds and model (implementation plan.md)"),
  table(["Experiment", "Inputs", "Accuracy", "Balanced acc.", "Macro-F1", "Recall OA", "Recall CA", "Recall MA", "Coverage*"],
    R.sb.map(q => [q.experiment.split(" ")[0], q.experiment.split(" ").slice(1).join(" ").replace("SpO2", "SpO\u2082"), pct(q.accuracy), f3(q["balanced accuracy"]), f3(q["macro-F1"]),
                   f2(q["recall OA"]), f2(q["recall CA"]), f2(q["recall MA"]), pct(q["coverage (with indeterminate)"])]),
    [1100, 1726, 900, 900, 900, 900, 900, 900, 800]),
  note("Gradient-boosting typer; every set also has the event duration. Gain from using both signals, mean [95% CI] over 1,000 bootstrap resamples of patients: against SpO\u2082 only, balanced accuracy " + R.sbd[0]["balanced accuracy difference"] + ", macro-F1 " + R.sbd[0]["macro-F1 difference"] + "; against PPG only, balanced accuracy " + R.sbd[1]["balanced accuracy difference"] + ", macro-F1 " + R.sbd[1]["macro-F1 difference"] + "."),
  caption("Table 14. E7: obstructive vs central only, mixed apneas left out (2,367 apneas: 1,814 OA, 553 CA; implementation plan.md)"),
  table(["How the OA and CA apneas are typed", "Accuracy", "Balanced acc.", "Recall OA", "Recall CA", "Precision CA", "F1 CA", "AUC"],
    R.e7.map(q => [q.scoring, pct(q.accuracy), f3(q["balanced accuracy"]), f2(q["recall OA"]), f2(q["recall CA"]),
                   f2(q["precision CA"]), f2(q["F1 CA"]), f3(q["AUC (CA vs OA)"])]),
    [3226, 900, 900, 800, 800, 900, 700, 800]),
  note("Same folds, inputs and model settings as the 3-class typer. Always answering obstructive: accuracy 76.6%, balanced accuracy 0.500. With indeterminate allowed, E7 types " + pct(R.e7[2]["coverage (with indeterminate)"]) + " of these apneas. E7 minus the 3-class model with the mixed option removed, mean [95% CI] over 1,000 patient resamples: " + R.e7d.map(q => q[Object.keys(q)[0]] + " " + (q.mean >= 0 ? "+" : "") + q.mean.toFixed(3) + " [" + (q["95% CI low"] >= 0 ? "+" : "") + q["95% CI low"].toFixed(3) + ", " + (q["95% CI high"] >= 0 ? "+" : "") + q["95% CI high"].toFixed(3) + "]").join("; ") + "."),
  caption("Table 15. Deep models M3\u2013M6 on the same 2,772 apneas and folds (OSASUD Classification Plan; main comparison M5 vs M6)"),
  table(["Model", "Accuracy", "Balanced acc.", "Macro-F1", "Recall OA", "Recall CA", "Recall MA", "Precision MA", "False MA"],
    R.dm.map(q => [q.model.replace("M2 gradient boosting (features)", "M2 gradient boosting (features, reference)"), pct(q.accuracy), f3(q["balanced accuracy"]), f3(q["macro-F1"]),
                   f2(q["recall OA"]), f2(q["recall CA"]), f2(q["recall MA"]), f2(q["precision MA"]), String(q["false MA predictions"])]),
    [2326, 900, 900, 800, 800, 800, 800, 900, 800]),
  note("Every model sees the same 165 s window (30 s before onset to 135 s after): PPG at 25 Hz, SpO\u2082 and a PPG-valid mask. Only M6 gets the phase of every second (baseline, event thirds, recovery); the control gets a single \u201cinside the event\u201d channel. Same training budget for all; settings, epochs and the indeterminate threshold are chosen on validation patients; 5 seeds averaged. Mixed recall over the 5 seeds: " + R.dm.filter(q => q["recall MA, 5 seeds"]).map(q => q.model.split(" ")[0] + (q.model.includes("control") ? " + mask" : "") + " " + q["recall MA, 5 seeds"]).join(", ") + ". Differences, mean [95% CI] over 1,000 patient resamples: " + R.dmd.map(q => q.pair + ": mixed recall " + q["recall MA"] + ", false mixed " + q["false MA predictions"] + ", macro-F1 " + q["macro-F1"]).join("; ") + "."),
  caption("Table 16. M7: gradient boosting (M2) + phase-aware deep model (M6), probabilities averaged (OSASUD Classification Plan)"),
  table(["Model", "Accuracy", "Balanced acc.", "Macro-F1", "Recall OA", "Recall CA", "Recall MA", "Precision MA", "False MA"],
    R.m7.map(q => [q.model, pct(q.accuracy), f3(q["balanced accuracy"]), f3(q["macro-F1"]),
                   f2(q["recall OA"]), f2(q["recall CA"]), f2(q["recall MA"]), f2(q["precision MA"]), String(q["false MA predictions"])]),
    [2326, 900, 900, 800, 800, 800, 800, 900, 800]),
  note("Same apneas and folds as Table 15. M7 averages the two models\u2019 probabilities with equal weights; the indeterminate threshold comes from validation patients. Calibration was fitted on validation patients and checked on test patients (class-balanced log loss; a uniform guess scores 1.099): " + R.m7c.map(q => q.model.split(" ")[0] + " uncalibrated " + f3(q.uncalibrated) + ", temperature " + f3(q.temperature) + ", Platt " + f3(q.Platt)).join("; ") + ". " + R.m7.filter(q => q.model.includes("validation")).map(q => "M2 weight chosen on validation patients, per fold: " + q["M2 weight per fold"] + ". ").join("") + "Differences, mean [95% CI] over 1,000 patient resamples: " + R.m7d.map(q => q.pair + ": balanced accuracy " + q["balanced accuracy"] + ", macro-F1 " + q["macro-F1"] + ", mixed recall " + q["recall MA"] + ", false mixed " + q["false MA predictions"]).join("; ") + "."),
  caption("Table 17. Optuna tuning, one study per fold on validation patients (OSASUD Classification Plan, section 7)"),
  table(["Model", "Settings", "Accuracy", "Balanced acc.", "Macro-F1", "Recall CA", "Recall MA", "Precision MA", "False MA"],
    R.op.map(q => [q.model, q.settings, pct(q.accuracy), f3(q["balanced accuracy"]), f3(q["macro-F1"]),
                   f2(q["recall CA"]), f2(q["recall MA"]), f2(q["precision MA"]), String(q["false MA predictions"])]),
    [2226, 1100, 900, 850, 800, 800, 800, 900, 750]),
  note("Each outer fold has its own Optuna study, using only that fold\u2019s validation patients (one fifth of the training patients), so test patients are never used for a choice. M2: 50 trials per fold (learning rate, trees, leaves, events per leaf, L2 penalty). M5, M6 and the event-mask control: the same budget of 20 trials per fold (learning rate 1e-4\u20131e-3, dropout 0.2\u20130.5, batch 16/32/64, weighted cross-entropy or focal loss), then 5 seeds. The first trial is always the previous setting. Tuned M7 = tuned M2 + tuned M6, as in Table 16. Validation macro-F1, previous setting \u2192 best trial (mean over folds): " + [...new Set(R.opp.map(q => q.model))].map(m => { const g = R.opp.filter(q => q.model === m); const mean = k => g.reduce((a, q) => a + q[k], 0) / g.length; return m.split(" ")[0] + (m.includes("control") ? " + mask" : "") + " " + f3(mean("default validation macro-F1")) + " \u2192 " + f3(mean("validation macro-F1")); }).join(", ") + ". Differences, mean [95% CI] over 1,000 patient resamples: " + R.opd.map(q => q.pair + ": balanced accuracy " + q["balanced accuracy"] + ", macro-F1 " + q["macro-F1"] + ", mixed recall " + q["recall MA"] + ", false mixed " + q["false MA predictions"]).join("; ") + "."),
  caption("Table 18. E5: typing the same 2,772 expert-marked apneas with the PPG at 80 Hz and at 25 Hz (implementation plan.md)"),
  table(["Experiment", "Accuracy", "Balanced acc.", "Macro-F1", "Recall OA", "Recall CA", "Recall MA", "Coverage", "Macro-F1 on typed"],
    R.e5t.map(q => [q.experiment, pct(q.accuracy), f3(q["balanced accuracy"]), f3(q["macro-F1"]), f2(q["recall OA"]),
                    f2(q["recall CA"]), f2(q["recall MA"]), pct(q["coverage (with indeterminate)"]), f3(q["macro-F1 on typed"])]),
    [2226, 900, 900, 850, 800, 800, 800, 900, 850]),
  note("The raw PPG was resampled from 80 to 25 Hz (a watch’s rate) with an anti-alias filter (resample_poly 5/16), rounded and clipped like the stored signal; pulse detection, quality checks and all PPG features were then computed again. SpO₂, labels, folds and model settings are unchanged, and the apneas are the same as in Table 13, so the comparison is paired. Clean PPG seconds per night (median): 80 Hz " + pct(R.e5s["clean PPG seconds, 80 Hz"]) + ", 25 Hz " + pct(R.e5s["clean PPG seconds, 25 Hz"]) + "; beats found at 25 Hz relative to 80 Hz: " + f3(R.e5s["beats found, 25 / 80 Hz"]) + "; pulse rate differs by a median " + R.e5s["pulse rate difference (median abs., bpm)"].toFixed(2) + " bpm. Usable for typing, 80 → 25 Hz: " + R.e5u.map(q => q.type + " " + q["usable at 80 Hz"].toLocaleString("en-US") + " → " + q["usable at 25 Hz"].toLocaleString("en-US")).join(", ") + ". Differences, mean [95% CI] over 1,000 patient resamples: " + R.e5d.map(q => q.pair + ": balanced accuracy " + q["balanced accuracy"] + ", macro-F1 " + q["macro-F1"] + ", central recall " + q["recall CA"] + ", mixed recall " + q["recall MA"]).join("; ") + "."),
  caption("Table 19. E5: the whole two-stage pipeline with the PPG at 80 Hz and at 25 Hz (variant C for typing and night indices)"),
  table(["Measure", "80 Hz", "25 Hz"],
    R.e5p.map(q => { const fmt = v => (/typed$|given a type$|accuracy on typed$/.test(q.measure) && !/macro|balanced/.test(q.measure)) ? pct(parseFloat(v)) : /detected apneas$|typed central$|found$|false positives$/.test(q.measure) ? Math.round(parseFloat(v)).toLocaleString("en-US") : (v.includes(".") ? parseFloat(v).toFixed(q.measure.includes("mean abs") ? 1 : 3) : v);
                     return [q.measure.replace("C: ", "Variant C: ").replace("CAI", "central apnea index"), fmt(q["80 Hz"]), fmt(q["25 Hz"])]; }),
    [5226, 2000, 2000]),
  note("Stage 1, the Stage 2 models and the gate are retrained on 25 Hz features with the same folds and settings, and detections are quality-checked at 25 Hz. “Stage 2 alone” types the expert-marked apneas with variant A’s model. Indices are events per hour against the expert, Pearson r over 30 patients."),
  caption("Table 20. E4: the effort belts added as an upper bound, on the same 2,772 expert-marked apneas (implementation plan.md)"),
  table(["Experiment", "Accuracy", "Balanced acc.", "Macro-F1", "Recall OA", "Recall CA", "Recall MA", "Coverage", "Macro-F1 on typed"],
    R.e4t.map(q => [q.experiment, pct(q.accuracy), f3(q["balanced accuracy"]), f3(q["macro-F1"]), f2(q["recall OA"]),
                    f2(q["recall CA"]), f2(q["recall MA"]), pct(q["coverage (with indeterminate)"]), f3(q["macro-F1 on typed"])]),
    [2226, 900, 900, 850, 800, 800, 800, 900, 850]),
  note("The thoracic and abdominal effort belts (10 Hz, from the same PSG) are not a wearable signal; E4 shows how much typing would gain from a direct measure of breathing effort. Each belt and their sum are band-passed to 0.1\u20131 Hz and scaled per night. Features (as for the PPG): breathing amplitude during the event, its first and last third, second against first half and recovery, each against the 30 s baseline; the event amplitude against the whole night; the share of event seconds with almost no movement; thorax\u2013abdomen correlation and the sum against the parts. Same model, folds and apneas as Table 13. Differences, mean [95% CI] over 1,000 patient resamples: " + R.e4d.map(q => q.pair + ": balanced accuracy " + q["balanced accuracy"] + ", macro-F1 " + q["macro-F1"] + ", central recall " + q["recall CA"] + ", mixed recall " + q["recall MA"]).join("; ") + "."),
  caption("Table 21. Remaining items of the OSASUD Classification Plan: pulse-rate variability and pulse shape (section 4), patient balancing (section 7), coverage per type (section 8)"),
  table(["Experiment", "Balanced acc.", "Macro-F1", "Recall OA", "Recall CA", "Recall MA", "Precision MA", "Coverage OA", "Coverage CA", "Coverage MA"],
    R.pit.map(q => { const c = R.pic.find(r => r.experiment === q.experiment);
      return [q.experiment, f3(q["balanced accuracy"]), f3(q["macro-F1"]), f2(q["recall OA"]), f2(q["recall CA"]), f2(q["recall MA"]), f2(q["precision MA"]),
              pct(c["coverage OA"]), pct(c["coverage CA"]), pct(c["coverage MA"])]; }),
    [2326, 800, 800, 750, 750, 750, 800, 850, 850, 850]),
  note("Feature model M2 on the same 2,772 expert-marked apneas and folds as Table 13. Pulse-rate variability: RMSSD and SDNN of the pulse intervals during the event and in recovery against the 30 s baseline. Pulse shape: per-beat rise time and width at half amplitude, event and recovery against baseline, second half against first half. Patient balancing: each training event weighted by 1 / (events of its type from the same patient) (full) or its square root, then the three types scaled to the same total weight. Coverage: share of each type given a subtype when the model may answer indeterminate. Differences against E3, mean [95% CI] over 1,000 patient resamples: " + R.pid.map(q => q.pair + ": balanced accuracy " + q["balanced accuracy"] + ", macro-F1 " + q["macro-F1"] + ", central recall " + q["recall CA"] + ", mixed recall " + q["recall MA"] + ", false mixed " + q["false MA predictions"]).join("; ") + ". Variation across patients (M2, patients with at least 5 events of the type): " + R.pis.map(q => q.type + " " + q["patients with >= 5 events"] + " patients, median recall " + f2(q["median recall"]) + " (" + f2(q.lowest) + "\u2013" + f2(q.highest) + ")").join("; ") + "." + (R.pim.length ? " Mixed-apnea recall, M6 minus M5, per patient with at least 5 mixed apneas: " + [...new Set(R.pim.map(q => q.settings))].map(st => { const g = R.pim.filter(q => q.settings === st), d = g.map(q => q["M6 - M5"]).sort((x, y) => x - y), med = d.length % 2 ? d[(d.length - 1) / 2] : (d[d.length / 2 - 1] + d[d.length / 2]) / 2;
      return st + ": M6 better in " + d.filter(x => x > 0).length + " of " + d.length + ", worse in " + d.filter(x => x < 0).length + ", median " + (med >= 0 ? "+" : "\u2212") + Math.abs(med).toFixed(2) + " (" + d[0].toFixed(2) + " to " + d[d.length - 1].toFixed(2) + ")"; }).join("; ") + "." : "")),
  caption("Table 22. Further samsung.pdf checks: whole-night ODI3 as an input (OSASUD) and the UCD Sleep Apnea Database with SpO\u2082 only"),
  table(["Setting", "Events", "Accuracy", "Balanced acc.", "95% CI", "Macro-F1", "Recall OA", "Recall CA", "Recall MA"],
    [...R.xo.map(q => [q.experiment, "2772", pct(q.accuracy), f3(q["balanced accuracy"]), "", f3(q["macro-F1"]), f2(q["recall OA"]), f2(q["recall CA"]), f2(q["recall MA"])]),
     ...R.xu.map(q => [q.setting, String(q.events), pct(q.accuracy), f3(q["balanced accuracy"]), q["balanced accuracy 95% CI"].replace("-", "\u2013"), f3(q["macro-F1"]), f2(q["recall OA"]), f2(q["recall CA"]), f2(q["recall MA"])])],
    [2826, 650, 800, 800, 900, 750, 750, 750, 750]),
  note("Feature model M2. ODI3: SpO\u2082 drops of at least 3% per hour of SpO\u2082 over the whole night (section 9), given to every event of that night. Difference against E3, mean [95% CI] over 1,000 patient resamples: " + R.xod.map(q => "balanced accuracy " + q["balanced accuracy"] + ", macro-F1 " + q["macro-F1"] + ", central recall " + q["recall CA"] + ", mixed recall " + q["recall MA"]).join("; ") + ". UCD: 25 overnight PSGs with expert obstructive, central and mixed apneas but no PPG waveform; the core SpO\u2082 set is event duration, SpO\u2082 baseline, drop, timing of the lowest value, desaturation slope and recovery (the UCD windows are too short for the periodicity features). Intervals resample patients or subjects. Trained on OSASUD, tested on UCD, rows expert and columns predicted OA/CA/MA: " + R.xuc.map(q => q.expert + " " + [q.OA, q.CA, q.MA].join("/")).join("; ") + "."),
  caption("Table 23. Simulated apnoea (PhysioNet): PPG-derived respiration from neck PPG in 20 healthy adults"),
  table(["PPG settings", "PDR signal", "Breathing rate error (median, /min)", "Within 2 /min", "Drop during hold", "Drop, normal breathing", "AUROC hold vs normal", "95% CI"],
    R.xsh.map(q => { const r = R.xsr.find(x => x.settings === q.settings && x["PDR signal"] === q["PDR signal"]);
      return [q.settings, q["PDR signal"], r ? f2(r["breathing rate, median abs. error (breaths/min)"]) : "\u2013", r ? pct(r["breathing rate within 2 breaths/min"]) : "\u2013",
              pct(q["share with a drop, hold"]), pct(q["share with a drop, normal"]), f2(q["AUROC (drop = breath hold)"]), q["AUROC 95% CI"].replace("-", "\u2013")]; }),
    [2026, 1100, 1100, 850, 900, 1000, 1000, 1000]),
  note("The section 3 PPG code on each 60 s trial: with its finger-PPG settings, and adapted to the neck PPG (pulse band 0.7\u20133 Hz, beats at least 0.6 heart periods apart), because the neck signal has several waves per heartbeat. Heart rate from the beats differs from the autocorrelation heart rate by a median of " + [...new Set(R.xsr.map(q => q.settings))].map(st => f2(R.xsr.find(q => q.settings === st)["heart rate from beats vs autocorrelation, median abs. difference (bpm)"]) + " bpm (" + st + ")").join(" and ") + ". Breathing rate: normal-breathing trials, against the rate from the circuit's differential pressure. Breath hold: PDR modulation during the hold against the 20 s before it; normal-breathing trials use the same seconds. \u201cStrongest of the three\u201d asks whether any PDR signal keeps modulating. AUROC intervals resample subjects."),
  caption("Table 24. Lab channels (airflow, belts, snoring, position, SpO\u2082; not a wearable model): typing accuracy on the same 2,772 expert-marked apneas"),
  table(["Model", "Accuracy", "95% CI", "Balanced acc.", "Macro-F1", "Recall OA", "Recall CA", "Recall MA", "Patients \u2265 80%"],
    R.lt.map(q => [q.model, pct(q.accuracy), q["accuracy 95% CI"].split("-").map(x => pct(+x)).join("\u2013"), f3(q["balanced accuracy"]), f3(q["macro-F1"]),
                   f2(q["recall OA"]), f2(q["recall CA"]), f2(q["recall MA"]), q["patients with accuracy >= 80%"]]),
    [2326, 850, 1250, 850, 800, 750, 750, 750, 700]),
  note("Same folds as Table 13; always answering obstructive gives 65.4%. E3 and E4 are repeated from Tables 13 and 20. These channels are the ones the scorers used to label the events, so this is an upper bound for OSASUD, not a wearable result. Gradient boosting: 105 features per apnea from airflow, thorax, abdomen and their sum (breathing amplitude during the event, per third and in the first and last 10 s, against the 30 s before and the night; when effort returns; regularity; thorax\u2013abdomen correlation; effort against airflow), airflow flutter, snoring, position and SpO\u2082; \u201cbelts only\u201d uses the 67 belt features. CNN: five residual 1-D convolution blocks on 8 channels at 10 Hz (30 s before to 90 s after the onset: airflow, thorax, abdomen, sum, flutter, snoring, SpO\u2082, event mask), three networks per fold, each stopping early on a different training fold. Ensemble: mean of the gradient-boosting and CNN probabilities. Differences, mean [95% CI] over 1,000 patient resamples: " + R.ld.map(q => q.pair + ": accuracy " + q.accuracy + ", balanced accuracy " + q["balanced accuracy"] + ", mixed recall " + q["recall MA"]).join("; ") + "."),
  h1("4. Key findings"),
  bullet(["Stage 1 finds about two thirds of expert events, and the estimated AHI tracks the expert AHI (r = 0.84)."]),
  bullet(["Central-apnea typing improved after training Stage 2 on Stage 1\u2019s detections and adding flatness, persistence and periodicity features. In variant C, 110 detected central apneas are typed central (before: 19), central-apnea F1 is 0.41 (before: 0.10) and the central apnea index tracks the expert better (r = 0.69, before: 0.51)."]),
  bullet(["Typing accuracy (65% in variant C) now beats always answering obstructive (59%); balanced accuracy is 0.52 against 0.33 for chance."]),
  bullet(["Trade-offs: the mixed apnea index correlation fell from 0.83 to 0.76, and one patient whose expert central apnea index is below 5/h is now flagged \u2265 5/h. Only 1 of the 4 patients with a central apnea index \u2265 5/h is found."]),
  bullet(["Hypopneas remain hard to separate from apneas with PPG and SpO\u2082 alone: 76% pass the gate."]),
  bullet(["Plan M1 vs M2 (Table 12): Random Forest reaches a higher plain accuracy (70.4% against 67.0%) by answering obstructive more often; balanced accuracy is about the same (0.51 against 0.50). The phase thirds show the expected pattern on average but did not raise mixed-apnea recall (Random Forest 0.28 \u2192 0.24, gradient boosting 0.30 \u2192 0.29)."]),
  bullet(["Signal baselines (Table 13): both signals together type best, but the patient-bootstrap intervals include zero, so with 30 patients PPG's added value is not proven. PPG drives central-apnea recall (0.35 against 0.29 with SpO\u2082 only); SpO\u2082 alone finds the most mixed apneas (0.39 against 0.30 with both). In the full pipeline the central apnea index tracks the expert with r = 0.70 using both signals, 0.54 with PPG only and 0.43 with SpO\u2082 only."]),
  bullet(["E7 (Table 14): training without mixed apneas barely helps (balanced accuracy 0.651 against 0.640; the interval includes zero), and accuracy is only just above always answering obstructive (77.9% against 76.6%). Mixed apneas are not the main problem: obstructive and central apneas are hard to tell apart with these features."]),
  bullet(["Deep models M3\u2013M6 (Table 15): all type worse than the feature model M2 (macro-F1 0.43\u20130.47 against 0.514) and make many more false mixed calls (368\u2013526 against 146). Main comparison: the phase-aware M6 does not improve mixed-apnea recall over M5 (0.378 against 0.494; difference \u22120.113, 95% CI \u22120.193 to \u22120.019). It makes fewer false mixed calls (368 against 526; \u2212159, CI \u2212295 to \u221241), so it trades recall for precision. The control that only knows the event boundaries makes the same trade and does not differ from M6, so the phase structure itself adds nothing measurable. Results vary a lot between seeds (M5 mixed recall 0.33\u20130.57)."]),
  bullet(["M7 (Table 16): averaging the probabilities of M2 and M6 types slightly better than M2 alone (macro-F1 0.524 against 0.514), but the difference is not proven (+0.008, 95% CI \u22120.013 to +0.032), and mixed-apnea recall stays at about 0.3. It is clearly better than M6 alone (+0.067, CI +0.009 to +0.132). Calibration, which the plan asks for, could not be done reliably: on new patients every model is so overconfident that a uniform guess has a lower log loss; temperature scaling flattens the probabilities to uniform and Platt scaling makes the deep models worse. A weight tuned on validation patients favours the deep model and types worse (macro-F1 0.468)."]),
  bullet(["Optuna (Table 17): each fold was tuned on its own validation patients. Validation F1 rose in every study, but the gains on test patients were small. Tuned M2 types no better (macro-F1 0.506 against 0.514); it finds more mixed apneas (0.385 against 0.304) but makes about twice as many false mixed calls (298 against 146). The deep models gain 0.01–0.04 and stay below M2. After tuning, M6 finds as many mixed apneas as M5 (difference +0.024, 95% CI −0.113 to +0.115) and still makes fewer false mixed calls (−105, CI −185 to −37). Against the event-mask control the trade is unchanged, so there is still no evidence that the phase structure helps. Tuned M7 has the best macro-F1 so far (0.533), but its gain over tuned M2 is not proven (+0.021, CI −0.032 to +0.078)."]),
  bullet(["E5 (Tables 18 and 19): with the PPG resampled to 25 Hz, a watch\u2019s rate, the signal hardly changes (the same clean seconds and beats, pulse rate 0.4 bpm apart) and typing the same apneas is unchanged (balanced accuracy +0.001, 95% CI \u22120.013 to +0.012; macro-F1 \u22120.001, CI \u22120.017 to +0.011). Central recall is slightly higher (+0.034, CI 0.000 to +0.071) and mixed recall slightly lower (\u22120.022, CI \u22120.055 to +0.003). Detection is unchanged. In the whole pipeline Stage 2 leaves more detections indeterminate: variant C types 68% of detected apneas instead of 79%, with macro-F1 0.510 against 0.526, while the night indices are as good or better (AHI r 0.85, central apnea index r 0.74 against 0.69). So 25 Hz looks sufficient, but the indeterminate thresholds should be checked again on watch data."]),
  bullet(["E4 (Table 20): adding the effort belts, which a watch does not have, shows how much a direct measure of breathing effort would help. Balanced accuracy rises from 0.498 to 0.662 (+0.166, 95% CI +0.082 to +0.270) and accuracy from 67.0% to 78.0%. The gain is almost all in central apneas (recall 0.73 against 0.34; +0.390, CI +0.197 to +0.562). Mixed apneas gain little (recall 0.37 against 0.30; +0.071, CI \u22120.048 to +0.259). So most of the central-apnea error comes from PPG and SpO\u2082 seeing effort only indirectly, while mixed apneas stay hard even with the belts. The bound is optimistic, because the scorers used the belts to label the events."]),
  bullet(["Remaining plan items (Table 21): pulse-rate variability and pulse shape add nothing (balanced accuracy \u22120.002, 95% CI \u22120.018 to +0.009; mixed recall \u22120.033, CI \u22120.072 to \u22120.008). Patient balancing does not help either (\u22120.010 full, \u22120.007 square root; both intervals include zero). With the indeterminate option, 83% of obstructive but only 69% of central and 69% of mixed apneas get a type, so central and mixed events are withheld more often. Across patients, median recall is 0.88 for obstructive, 0.24 for central and 0.13 for mixed apneas. M6 beats M5 on mixed recall in only 1 (section 8.7 settings) or 2 (Optuna settings) of 9 patients and is worse in 5 or 3, so the phase-aware model gives no consistent gain for mixed apneas."]),
  bullet(["Further samsung.pdf checks (Tables 22 and 23): adding the whole-night oxygen desaturation index as an input slightly hurts (balanced accuracy \u22120.021, 95% CI \u22120.049 to +0.003; macro-F1 \u22120.025, CI \u22120.064 to \u22120.001), because one value per night mostly identifies the patient. On the UCD database with SpO\u2082 only, a model trained and tested on UCD reaches balanced accuracy 0.459 (CI 0.353\u20130.518), similar to OSASUD with SpO\u2082 only, but a model trained on OSASUD does not transfer to UCD (0.366, CI 0.345\u20130.397; 274 of 341 central apneas called obstructive). On simulated apnoea (neck PPG, healthy adults), the PPG-baseline breathing signal gives the breathing rate well (median error 0.23 breaths/min) but detects breath holds only weakly (AUROC 0.71, CI 0.62\u20130.80), as samsung.pdf warns."]),
  bullet(["Lab channels (Table 24): with airflow, belts, snoring, position and SpO\u2082, which the scorers used and a watch does not have, typing goes well above 80%. The 1-D CNN on the raw signals types 87.7% of the apneas correctly (95% CI 84.8\u201391.5%; balanced accuracy 0.829, macro-F1 0.822), with recall 0.92 obstructive, 0.84 central and 0.72 mixed, and 26 of 30 patients typed at least 80% correctly. That is +0.209 accuracy over PPG + SpO\u2082 (CI +0.138 to +0.281) and +0.097 over E4 (CI +0.049 to +0.141). Gradient boosting on lab features reaches 83.4% (belts only 83.2%). So the three types can be learned from 30 patients once breathing effort and airflow are measured directly; the wearable gap is a signal problem, not a model problem."]),
  bullet(["No wearable model (PPG + SpO\u2082) is near the plan's 80% targets: central and mixed recall stay at about 0.3\u20130.4."]),
);

const doc = new Document({
  creator: "Munim07-BD", title: "Sleep apnea event classification: dataset, model and results",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } }, children: body }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
