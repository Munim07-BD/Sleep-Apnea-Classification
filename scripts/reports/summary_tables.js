// Short project summary with three tables: wearable vs lab channels, every model, samsung.pdf vs what was done.
// Usage: node scripts/reports/summary_tables.js "reports/Project Summary and Results.docx"
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  ShadingType, BorderStyle, HeadingLevel, LevelFormat } = require("docx");
const OUT = process.argv[2];
const FONT = "Arial";
const W = 9026;                               // A4 width minus 1" margins (DXA)

const run = t => typeof t === "string" ? new TextRun(t) : t;
const p = (parts, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts, children: [].concat(parts).map(run) });
const b = t => new TextRun({ text: t, bold: true });
const bullet = parts => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 },
  children: [].concat(parts).map(run) });
const caption = t => new Paragraph({ spacing: { before: 160, after: 80 }, keepNext: true,
  children: [new TextRun({ text: t, bold: true, size: 20 })] });
const note = t => new Paragraph({ spacing: { before: 80, after: 200 },
  children: [new TextRun({ text: t, size: 18 })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };
const GROUP = "D9E1F2", BEST = "E2EFDA";
const FILL = { "Yes": "E2EFDA", "Done": "E2EFDA", "Partly": "FFF2CC", "Limited": "FFF2CC", "No": "F8CBAD", "No access": "F8CBAD" };

// rows: arrays of strings, a string = group row, or { cells, best: true } = highlighted row
function table(header, rows, widths, { center = [], status = -1, split = false } = {}) {
  const margins = { top: 50, bottom: 50, left: 90, right: 90 };
  const cell = (txt, i, o = {}) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, margins,
    children: [new Paragraph({ keepNext: !o.last && !split, alignment: center.includes(i) && !o.head ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text: txt, size: 17, font: FONT, bold: !!(o.head || o.best), color: "000000" })] })],
  });
  const body = rows.map((r, k) => {
    const last = k === rows.length - 1;
    if (typeof r === "string")
      return new TableRow({ cantSplit: true, children: [new TableCell({ columnSpan: widths.length, borders, margins,
        width: { size: W, type: WidthType.DXA },
        children: [new Paragraph({ keepNext: true, children: [new TextRun({ text: r, bold: true, size: 17, font: FONT })] })] })] });
    const cells = Array.isArray(r) ? r : r.cells;
    return new TableRow({ cantSplit: true, children: cells.map((t, i) => cell(t, i, { last, best: r.best })) });
  });
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, { head: true })) }), ...body] });
}

const REC = "Recall: obstructive / central / mixed";

// Table 1: wearable vs lab channels
const t1 = table(["Signals and model", "Accuracy [95% CI]", "Balanced accuracy", "Macro-F1", REC], [
  ["PPG + SpO\u2082 (wearable), gradient boosting", "67.0% [57.3, 76.7]", "0.498", "0.514", "0.85 / 0.34 / 0.30"],
  ["PPG + SpO\u2082 + chest and abdomen belts, gradient boosting", "78.0% [71.6, 85.6]", "0.662", "0.663", "0.89 / 0.73 / 0.37"],
  ["Lab channels, gradient boosting on measured features", "83.4% [78.7, 88.8]", "0.749", "0.750", "0.92 / 0.72 / 0.60"],
  ["Chest and abdomen belts only, gradient boosting on improved features", "83.2% [77.9, 89.2]", "0.738", "0.740", "0.92 / 0.73 / 0.56"],
  { best: true, cells: ["Lab channels, 1-D convolutional neural network on the raw signals", "87.7% [84.8, 91.5]", "0.829", "0.822", "0.92 / 0.84 / 0.72"] },
  ["Lab channels, gradient boosting and neural network combined", "85.7% [82.1, 90.4]", "0.782", "0.784", "0.93 / 0.78 / 0.64"],
], [3026, 1800, 1200, 1000, 2000], { center: [1, 2, 3, 4] });

// Table 2: every model
const t2 = table(["Model", "Accuracy", "Balanced accuracy", "Macro-F1", REC], [
  "Reference (no signals)",
  ["Always answer \u201cobstructive\u201d", "65.4%", "0.333", "\u2013", "1 / 0 / 0"],
  "Wearable: blood oxygen (SpO\u2082) only",
  ["Gradient boosting", "58.4%", "0.464", "0.462", "0.72 / 0.29 / 0.39"],
  "Wearable: pulse light sensor (PPG) only",
  ["Gradient boosting, PPG at 80 Hz", "65.9%", "0.479", "0.492", "0.85 / 0.35 / 0.24"],
  ["Gradient boosting, PPG at 25 Hz (a watch\u2019s sampling rate)", "65.5%", "0.488", "0.499", "0.83 / 0.37 / 0.26"],
  "Wearable: PPG + SpO\u2082",
  ["Gradient boosting (main model)", "67.0%", "0.498", "0.514", "0.85 / 0.34 / 0.30"],
  ["Gradient boosting + features for each third of the event", "67.3%", "0.502", "0.518", "0.85 / 0.36 / 0.29"],
  ["Random Forest", "70.4%", "0.507", "0.532", "0.92 / 0.32 / 0.28"],
  ["Random Forest + features for each third of the event", "70.5%", "0.509", "0.532", "0.91 / 0.39 / 0.24"],
  ["Gradient boosting, PPG at 25 Hz (a watch\u2019s sampling rate)", "66.6%", "0.499", "0.513", "0.84 / 0.37 / 0.28"],
  ["Gradient boosting + heart-rate variability and pulse shape", "67.5%", "0.496", "0.512", "0.86 / 0.35 / 0.27"],
  ["Gradient boosting, every patient weighted equally", "67.7%", "0.489", "0.505", "0.88 / 0.33 / 0.26"],
  ["Gradient boosting, patients weighted partly equally (square root)", "67.2%", "0.491", "0.507", "0.86 / 0.34 / 0.27"],
  ["Gradient boosting + whole-night oxygen desaturation index", "65.6%", "0.477", "0.492", "0.85 / 0.29 / 0.30"],
  ["Gradient boosting, automatically tuned (Optuna)", "62.0%", "0.509", "0.506", "\u2013 / 0.40 / 0.39"],
  ["1-D convolutional neural network (CNN)", "56.4%", "0.431", "0.427", "0.71 / 0.27 / 0.31"],
  ["CNN + BiLSTM (a recurrent network)", "55.4%", "0.448", "0.432", "0.68 / 0.23 / 0.44"],
  ["CNN + BiLSTM + attention", "56.2%", "0.491", "0.466", "0.65 / 0.33 / 0.49"],
  ["CNN + BiLSTM + attention, automatically tuned", "58.4%", "0.488", "0.475", "\u2013 / 0.47 / 0.32"],
  ["CNN + BiLSTM + attention, told the phase of each second", "59.7%", "0.457", "0.453", "0.76 / 0.24 / 0.38"],
  ["Same phase-aware network, automatically tuned", "61.7%", "0.487", "0.489", "\u2013 / 0.35 / 0.35"],
  ["CNN + BiLSTM + attention, told only where the event is", "59.7%", "0.467", "0.467", "0.74 / 0.33 / 0.34"],
  ["Same network, automatically tuned", "59.1%", "0.520", "0.499", "\u2013 / 0.43 / 0.46"],
  ["Gradient boosting + phase-aware network, probabilities averaged", "68.5%", "0.506", "0.524", "0.88 / 0.32 / 0.32"],
  ["Same combination, both automatically tuned", "67.6%", "0.519", "0.533", "\u2013 / 0.36 / 0.35"],
  ["Gradient boosting + attention network, probabilities averaged", "68.1%", "0.508", "0.526", "0.87 / 0.34 / 0.32"],
  "Lab channels (upper bound, not wearable)",
  ["PPG + SpO\u2082 + chest and abdomen belts, gradient boosting", "78.0%", "0.662", "0.663", "0.89 / 0.73 / 0.37"],
  ["Chest and abdomen belts only, gradient boosting", "77.0%", "0.658", "0.660", "0.88 / 0.64 / 0.45"],
  ["Chest and abdomen belts only, gradient boosting on improved features", "83.2%", "0.738", "0.740", "0.92 / 0.73 / 0.56"],
  ["Airflow + belts + snoring + body position + SpO\u2082, gradient boosting", "83.4%", "0.749", "0.750", "0.92 / 0.72 / 0.60"],
  { best: true, cells: ["Same channels, raw signals, 1-D convolutional neural network", "87.7%", "0.829", "0.822", "0.92 / 0.84 / 0.72"] },
  ["Same channels, gradient boosting and neural network combined", "85.7%", "0.782", "0.784", "0.93 / 0.78 / 0.64"],
  "Other settings (wearable signals)",
  ["Full system, detect then type: every detection typed", "66.0%", "0.507", "0.520", "0.87 / 0.36 / 0.29"],
  ["Full system: may also answer \u201cnot an apnea\u201d", "61.9%", "0.502", "0.495", "0.82 / 0.18 / 0.51"],
  ["Full system: filter out non-apneas first, then type", "65.1%", "0.515", "0.526", "0.86 / 0.37 / 0.31"],
  ["Obstructive vs central only, mixed left out (always obstructive = 76.6%)", "77.9%", "0.651", "\u2013", "0.89 / 0.41 / \u2013"],
  ["UCD Sleep Apnea Database, SpO\u2082 only, trained and tested on UCD", "44.4%", "0.459", "0.450", "0.40 / 0.43 / 0.55"],
  ["Trained on OSASUD, tested on the UCD database", "36.4%", "0.366", "0.283", "0.86 / 0.17 / 0.07"],
], [3626, 1300, 1200, 1100, 1800], { center: [1, 2, 3, 4], split: true });

// Table 3: samsung.pdf vs what was done
const t3 = table(["samsung.pdf asks for", "In OSASUD?", "What we did"], [
  "Signals",
  ["Heart rate, pulse amplitude and beat timing from PPG", "Yes", "Used in all wearable models"],
  ["Heart-rate variability and pulse shape", "Yes", "Tested: no gain"],
  ["Breathing signal derived from PPG", "Yes", "The core feature. It gives the breathing rate well on the simulated-apnoea data, but detects breath holds only weakly (AUROC 0.71)"],
  ["Pulse arrival time", "Partly", "Not done: needs ECG, which a watch or ring doesn\u2019t provide"],
  ["SpO\u2082, depth and duration of oxygen drops", "Yes", "Used (SpO\u2082 is recorded once per second)"],
  ["Oxygen desaturation index", "Yes", "Whole-night index tracks the expert apnea-hypopnea index (r = 0.85); as a typing input it slightly hurts"],
  ["Motion sensor: body position, movement, breathing motion", "No", "Not possible as a wearable input (OSASUD has only a lab position channel); position used only in the lab upper bound"],
  ["Extra breathing-effort sensor (belts)", "Yes", "Upper bounds only: 78.0% with PPG + SpO\u2082 + belts, 87.7% with the lab-channel neural network"],
  "Method",
  ["Two stages: detect a probable event, then classify it", "Done", "Built as one pipeline"],
  ["Probabilities plus \u201cindeterminate\u201d instead of a hard answer", "Done", "Confidence threshold set on training patients"],
  ["Three types: obstructive, central and mixed", "Done", "Throughout"],
  ["Combine events across the night", "Done", "Events per hour for each night, compared with the expert"],
  "Datasets",
  ["MESA, MrOS, Cleveland Family Study, HCHS/SOL", "No access", "Not done: needs a data-access request to the National Sleep Research Resource (NSRR)"],
  ["UCD Sleep Apnea Database (PhysioNet)", "Limited", "No PPG. SpO\u2082 only: balanced accuracy 0.46 within UCD; a model trained on OSASUD doesn\u2019t transfer (0.37)"],
  ["Simulated apnoea PPG (PhysioNet)", "Limited", "For development only. Breathing rate within 0.23 breaths/min; breath-hold detection weak"],
], [3100, 1100, 4826], { status: 1, center: [1] });

const doc = new Document({
  creator: "Munim07-BD",
  title: "Sleep apnea event classification: summary and results",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true, color: "000000" },
        paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "000000" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    children: [
      new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Sleep Apnea Event Classification: Summary and Results")] }),
      p([new TextRun({ text: "Status as of 16 December 2026", size: 20 })], { spacing: { after: 200 } }),
      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Summary")] }),
      bullet([b("Task: "), "sort sleep apneas that experts have already marked into three types (obstructive, central or mixed), using only signals a smartwatch or ring can record: PPG (the pulse light sensor) and SpO\u2082 (blood oxygen)."]),
      bullet([b("Data: "), "OSASUD, overnight recordings of 30 stroke-unit patients, with 2,772 usable apneas (1,814 obstructive, 553 central, 405 mixed)."]),
      bullet([b("Testing: "), "every model is trained on some patients and tested on different ones (5 rounds), so no patient is ever in both training and test data. Always answering \u201cobstructive\u201d already gets 65.4%, so a useful model must beat that."]),
      bullet([b("Built: "), "one Colab notebook that runs every experiment, a results report, a progress report and a Samsung vs OSASUD comparison, all on GitHub."]),
      bullet([b("Wearable signals: "), "with PPG and SpO\u2082, no model gets past about 67\u201370% accuracy, and central and mixed apneas are mostly missed (about 3 in 10 found)."]),
      bullet([b("Lab channels: "), "with the sleep-lab breathing sensors (nasal airflow, chest and abdomen belts, snoring, body position and SpO\u2082), a 1-D convolutional neural network reaches 87.7%, and even the bottom of its 95% confidence interval is above 80%."]),
      bullet([b("Conclusion: "), "the shortfall comes from the wearable signals, not from the models. The lab result is an upper bound, not a wearable model, because the experts labelled the events from those same sensors."]),
      bullet([b("Measures: "), "accuracy is the share of apneas typed correctly. Balanced accuracy averages the three types equally (chance is 0.333). Macro-F1 averages each type\u2019s balance of correct calls and false calls (0 to 1). Recall is the share of each type that the model finds."]),

      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Results: wearable signals vs lab channels")] }),
      caption("Table 1. Typing accuracy on the same 2,772 apneas, tested on the same unseen patients"),
      t1,
      note("95% confidence intervals from 1,000 resamples of patients. Lab channels: nasal airflow, chest and abdomen belts, snoring, body position and SpO\u2082 (no PPG)."),

      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Results: every model, by input")] }),
      caption("Table 2. All models (2,772 expert-marked apneas unless the row says otherwise)"),
      t2,
      note("A dash means the number was not recorded. \u201cAutomatically tuned\u201d: the model\u2019s settings were chosen by the Optuna tuning tool, using training patients only. Full-system rows: the system first finds events in the whole night, then types them; they count only detected apneas that got a type. The phase-aware network is told whether each second is before, during or after the event."),

      new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("What Samsung asked for vs what we did with OSASUD")] }),
      caption("Table 3. samsung.pdf recommendations and their status"),
      t3,
      p(["Everything in samsung.pdf that OSASUD can support has been done. The remaining gaps need data we don\u2019t have: a motion sensor, ECG timing, or access to the large NSRR sleep datasets."], { spacing: { before: 200, after: 120 } }),
    ],
  }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
