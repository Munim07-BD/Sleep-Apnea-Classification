// Samsung's recommendations (samsung.pdf) against what the OSASUD dataset has and what the project did.
// Plain black and white, no internal experiment codes.
// Usage: node scripts/reports/samsung_vs_osasud.js "reports/Samsung vs OSASUD.docx"
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  BorderStyle, HeadingLevel, LevelFormat } = require("docx");
const OUT = process.argv[2];
const FONT = "Arial";

const run = t => typeof t === "string" ? new TextRun(t) : t;
const p = (parts, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts, children: [].concat(parts).map(run) });
const b = t => new TextRun({ text: t, bold: true });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const bullet = parts => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 },
  children: [].concat(parts).map(run) });

const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };
const margins = { top: 60, bottom: 60, left: 100, right: 100 };

// rows: arrays of strings, or a string = group row spanning all columns
function table(header, rows, widths, center = []) {
  const total = widths.reduce((a, c) => a + c, 0);
  const cell = (txt, i, o = {}) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, margins,
    children: [new Paragraph({ keepNext: !!o.head,
      alignment: center.includes(i) && !o.head ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text: txt, bold: !!(o.head || o.best), size: 18, font: FONT, color: "000000" })] })],
  });
  const body = rows.map((r, k) => {
    const last = k === rows.length - 1;
    if (typeof r === "string")
      return new TableRow({ cantSplit: true, children: [new TableCell({ columnSpan: widths.length, borders, margins,
        width: { size: total, type: WidthType.DXA },
        children: [new Paragraph({ keepNext: true, children: [new TextRun({ text: r, bold: true, size: 18, font: FONT })] })] })] });
    const cells = Array.isArray(r) ? r : r.cells;
    return new TableRow({ cantSplit: true, children: cells.map((t, i) => cell(t, i, { last, best: r.best })) });
  });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, { head: true })) }), ...body] });
}
const caption = t => new Paragraph({ spacing: { before: 120, after: 80 }, keepNext: true,
  children: [new TextRun({ text: t, bold: true, size: 20 })] });
const note = t => p([new TextRun({ text: t, size: 18 })], { spacing: { before: 80, after: 200 } });

const t1 = table(["Samsung asks for", "In OSASUD?", "Detail", "What we did"], [
  "From the pulse light sensor (PPG)",
  ["Heart rate", "Yes", "From the finger PPG (80 samples per second)", "Used (pulse rate around each event)"],
  ["Heart-rate variability", "Yes", "From the time between beats", "Tested: no gain"],
  ["Pulse amplitude", "Yes", "From the PPG waveform", "Used in all wearable models"],
  ["Pulse shape", "Yes", "From the PPG waveform", "Tested (rise time and pulse width): no gain"],
  ["Time between beats", "Yes", "From the PPG beats", "Used"],
  ["Pulse arrival time", "Partly", "Needs ECG timing; a watch or ring has no ECG", "Not done"],
  ["Breathing signal derived from PPG (does breathing continue during the apnea?)", "Yes", "From the PPG waveform", "Used; the core feature of the wearable models"],
  "From the red and infrared light (blood oxygen)",
  ["Blood oxygen (SpO₂)", "Partly", "Once per second only; no raw red/infrared waveform", "Used"],
  ["Depth and duration of oxygen drops", "Yes", "From SpO₂", "Used"],
  ["Oxygen desaturation index (drops of 3% or more per hour)", "Yes", "From SpO₂", "Used around each event. The whole-night index tracks the expert apnea-hypopnea index (r = 0.85); added as a typing input it slightly hurts"],
  "From the motion sensor (accelerometer)",
  ["Body position", "Partly", "A sleep-lab position sensor exists; no wrist or ring motion sensor", "Not a wearable input (project goal); used only in the lab-channel upper bound"],
  ["Movement and arousals", "No", "No accelerometer and no brain-wave (EEG) recording", "Not possible"],
  ["Breathing motion", "No", "No accelerometer", "Not possible"],
  "Extra breathing-effort sensor",
  ["Chest and abdomen belts", "Yes", "Chest and abdomen belts (10 samples per second)", "Upper bounds only, never a wearable input: 78.0% with PPG + SpO₂ + belts, 87.7% with all lab channels"],
  "Other sleep-lab sensors (not on Samsung's wearable list)",
  ["Nasal airflow", "Yes", "Nasal airflow sensor (20 samples per second)", "Lab-channel upper bound only"],
  ["Snoring", "Yes", "Snoring microphone (10 samples per second)", "Lab-channel upper bound only"],
], [2300, 1000, 2700, 3026], [1]);

const t2 = table(["Samsung suggests", "Status", "What we did"], [
  ["Two stages: first detect a probable apnea or hypopnea, then classify it", "Done", "Built as one pipeline: a detector scores every second of the night, then a classifier types each detected event"],
  ["Give probabilities plus “indeterminate” instead of a hard answer", "Done", "The classifier answers “indeterminate” when its confidence is below a threshold chosen on training patients"],
  ["Three types: obstructive, central and mixed (OSASUD labels all three)", "Done", "Used throughout"],
  ["Combine events across the night", "Done", "Events per hour for each night (apnea-hypopnea index and an index for each type), compared with the expert"],
], [3900, 900, 4226], [1]);

const t3 = table(["Dataset", "Status", "Reason"], [
  ["MESA Sleep (raw PPG at 256 samples per second)", "No access", "Needs a data-access request to the National Sleep Research Resource (NSRR)"],
  ["MrOS Sleep, Cleveland Family Study, HCHS/SOL", "No access", "Same NSRR access requirement"],
  ["UCD Sleep Apnea Database (PhysioNet)", "Limited use", "No PPG waveform, as samsung.pdf notes. With blood oxygen only, typing within UCD reaches balanced accuracy 0.46; a model trained on OSASUD does not transfer to UCD (0.37)"],
  ["Simulated apnoea PPG (PhysioNet)", "Limited use", "For algorithm development, not validation (samsung.pdf). The PPG breathing signal gives the breathing rate within 0.23 breaths per minute, but detects breath holds only weakly (AUROC 0.71)"],
], [2900, 1200, 4926], [1]);

const t4 = table(["Signals and model", "Accuracy", "95% CI", "Balanced accuracy", "Recall: obstructive / central / mixed"], [
  "Wearable signals (Samsung's design)",
  ["PPG + SpO₂, gradient boosting", "67.0%", "57.3–76.7%", "0.498", "0.85 / 0.34 / 0.30"],
  "Sleep-lab sensors (upper bound, not wearable)",
  ["PPG + SpO₂ + chest and abdomen belts, gradient boosting", "78.0%", "71.6–85.6%", "0.662", "0.89 / 0.73 / 0.37"],
  ["Lab channels, gradient boosting on measured features", "83.4%", "78.7–88.8%", "0.749", "0.92 / 0.72 / 0.60"],
  ["Chest and abdomen belts only, gradient boosting on improved features", "83.2%", "77.9–89.2%", "0.738", "0.92 / 0.73 / 0.56"],
  { best: true, cells: ["Lab channels, 1-D convolutional neural network on the raw signals", "87.7%", "84.8–91.5%", "0.829", "0.92 / 0.84 / 0.72"] },
  ["Lab channels, gradient boosting and neural network combined", "85.7%", "82.1–90.4%", "0.782", "0.93 / 0.78 / 0.64"],
], [3326, 950, 1350, 1100, 2300], [1, 2, 3, 4]);

const doc = new Document({
  creator: "Munim07-BD",
  title: "Samsung recommendations vs the OSASUD dataset",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { size: 36, bold: true, color: "000000", font: FONT },
        paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, color: "000000", font: FONT }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    children: [
      new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Samsung Recommendations vs the OSASUD Dataset")] }),
      p([new TextRun({ text: "Status as of 16 December 2026", size: 20 })], { spacing: { after: 200 } }),
      p(["samsung.pdf describes how a wearable (smartwatch or ring) could tell the types of sleep apnea apart. The four tables below compare what it recommends with what the OSASUD dataset contains and what we have done. ",
         "OSASUD has overnight recordings of 30 stroke-unit patients, with obstructive, central and mixed apneas marked by experts."]),
      bullet([b("PPG: "), "the pulse light sensor of a watch or ring (here a finger sensor)."]),
      bullet([b("SpO₂: "), "blood oxygen saturation, measured with red and infrared light."]),
      bullet([b("Lab channels: "), "sensors used only in a sleep lab: nasal airflow, chest and abdomen belts, snoring and body position."]),
      bullet([b("Upper bound: "), "a test with lab channels, to see how well the types can be told apart when breathing is measured directly. It is not a wearable model."]),

      h1("1. Signals Samsung lists for a wearable model"),
      caption("Table 1. Samsung's suggested inputs and whether OSASUD has them"),
      t1,
      h1("2. Method Samsung suggests"),
      caption("Table 2. Samsung's suggested method and its status"),
      t2,
      h1("3. Datasets Samsung recommends"),
      caption("Table 3. Recommended datasets (none of them is OSASUD)"),
      t3,
      h1("4. Why Samsung's warning about breathing effort matters"),
      caption("Table 4. Typing accuracy on the same 2,772 expert-marked apneas: wearable signals vs lab channels"),
      t4,
      note("Every model is trained on some patients and tested on different ones (5 rounds); always answering “obstructive” gives 65.4%. Accuracy: share of apneas typed correctly. Balanced accuracy: the three types weighted equally (chance is 0.333). Recall: share of each type the model finds. 95% CI: confidence interval from 1,000 resamples of patients. The experts labelled the events from the lab channels, so those rows are upper bounds, not wearable results."),
      p(["samsung.pdf warns that a wearable sees breathing effort only indirectly, and that the PPG breathing signal “isn't sufficiently reliable by itself”. ",
         "Table 4 shows the size of that gap. With PPG and SpO₂ the main model types 67% of apneas correctly (no wearable model we tried passes 70.4%). ",
         "A 1-D convolutional neural network given the lab channels reaches 87.7%, and finds 84% of central and 72% of mixed apneas instead of 34% and 30%. ",
         "So the three types can be learned from 30 patients once airflow and breathing effort are measured directly; the wearable shortfall comes from the signals, not from the models."]),

      h1("Summary"),
      p(["Everything in samsung.pdf that OSASUD can support has been done, including heart-rate variability, pulse shape, the whole-night oxygen desaturation index, the UCD database and the simulated apnoea dataset. ",
         "The gaps are pulse arrival time (needs ECG), the motion-sensor signals (OSASUD has no accelerometer, and body position is not a wearable input) and the large NSRR datasets (no access). ",
         "With PPG and SpO₂, typing stays at 67–70%; only the lab channels, which a watch or ring does not have, take it above 80% (87.7%, Table 4)."]),
    ],
  }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
