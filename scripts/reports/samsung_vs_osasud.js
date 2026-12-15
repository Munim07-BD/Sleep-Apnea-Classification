const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  ShadingType, BorderStyle, HeadingLevel } = require("docx");
const OUT = process.argv[2];
const FONT = "Arial";

const run = t => typeof t === "string" ? new TextRun(t) : t;
const p = (parts, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts, children: [].concat(parts).map(run) });
const b = t => new TextRun({ text: t, bold: true });
const h1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, keepNext: true, spacing: { before: 280, after: 120 }, children: [new TextRun(t)] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
const FILL = { "Yes": "E2EFDA", "Done": "E2EFDA", "Running": "E2EFDA", "Partly": "FFF2CC", "Not used": "FFF2CC",
  "Not done": "F8CBAD", "No": "F8CBAD", "No access": "F8CBAD", "Not possible": "F8CBAD", "Limited use": "FFF2CC" };
const GROUP = "D9E1F2";

function table(header, rows, widths, statusCols = []) {
  const total = widths.reduce((a, c) => a + c, 0);
  const cell = (txt, i, opt) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, margins: { top: 60, bottom: 60, left: 100, right: 100 },
    columnSpan: opt.span,
    shading: opt.head ? { type: ShadingType.CLEAR, fill: "1F3864", color: "auto" }
      : opt.group ? { type: ShadingType.CLEAR, fill: GROUP, color: "auto" }
      : (statusCols.includes(i) && FILL[txt] ? { type: ShadingType.CLEAR, fill: FILL[txt], color: "auto" } : undefined),
    children: [new Paragraph({ keepNext: !opt.last,
      alignment: statusCols.includes(i) && !opt.group ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text: txt, bold: opt.head || opt.group || (statusCols.includes(i) && !opt.head),
        size: 19, color: opt.head ? "FFFFFF" : "000000", font: FONT })] })],
  });
  const body = rows.map((r, k) => {
    const last = k === rows.length - 1;
    if (typeof r === "string")  // group heading row spanning all columns
      return new TableRow({ cantSplit: true, children: [new TableCell({
        columnSpan: widths.length, borders, margins: { top: 60, bottom: 60, left: 100, right: 100 },
        width: { size: total, type: WidthType.DXA }, shading: { type: ShadingType.CLEAR, fill: GROUP, color: "auto" },
        children: [new Paragraph({ keepNext: true, children: [new TextRun({ text: r, bold: true, size: 19, font: FONT })] })] })] });
    return new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, { last })) });
  });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, { head: true })) }), ...body] });
}
const caption = t => new Paragraph({ spacing: { before: 120, after: 80 }, keepNext: true,
  children: [new TextRun({ text: t, bold: true, size: 20 })] });
const note = t => p([new TextRun({ text: t, size: 18, color: "444444" })], { spacing: { before: 80, after: 200 } });

const W1 = [2300, 1000, 2900, 2826];
const t1 = table(["Samsung asks for", "In OSASUD?", "Detail", "What we did"], [
  "From PPG",
  ["Heart rate", "Yes", "From the 80 Hz finger PPG", "Used (pulse rate around each event)"],
  ["Heart-rate variability", "Yes", "From PPG beat-to-beat intervals", "Section 12: no gain"],
  ["Pulse amplitude", "Yes", "From the PPG waveform", "Used since E1"],
  ["Pulse morphology (shape)", "Yes", "From the PPG waveform", "Section 12: rise time and pulse width; no gain"],
  ["Inter-beat timing", "Yes", "From PPG beat intervals", "Used"],
  ["Pulse arrival time", "Partly", "Needs ECG timing; ECG is not a watch or ring input", "Not done"],
  ["PPG-derived respiration (does breathing modulation continue during the apnea?)", "Yes", "From the PPG waveform", "Used; the core feature since E1"],
  "From red/IR light",
  ["SpO₂", "Partly", "1 Hz values only; no raw red/IR waveform", "Used"],
  ["Desaturation depth and duration", "Yes", "From SpO₂", "Used"],
  ["Oxygen desaturation index", "Yes", "From SpO₂", "Used: ≥3% dips around each event. Whole-night ODI3 tracks the expert AHI (r = 0.85, section 9); as a typing input it slightly hurts (section 13)"],
  "From the IMU (accelerometer)",
  ["Body position", "Partly", "A lab body-position channel exists; no wrist or ring IMU", "Not a wearable input (project goal); used only in the section 14 lab-channel upper bound"],
  ["Movement / arousals", "No", "No accelerometer and no EEG", "Not possible"],
  ["Breathing motion from the IMU", "No", "No accelerometer", "Not possible"],
  "Extra respiratory-effort sensor",
  ["Chest and abdomen effort belts", "Yes", "Thorax and abdomen belts, 10 Hz", "Upper bounds only, never a wearable input: E4 (belts added to PPG + SpO₂, 78.0%) and section 14 (lab channels, 87.7%)"],
  "Other lab channels (not on Samsung's wearable list)",
  ["Nasal airflow", "Yes", "PSG nasal flow, 20 Hz", "Section 14 upper bound only"],
  ["Snoring", "Yes", "PSG snore channel, 10 Hz", "Section 14 upper bound only"],
], W1, [1]);

const W2 = [4600, 1100, 3326];
const t2 = table(["Samsung suggests", "Status", "Where"], [
  ["Stage 1: detect a probable apnea or hypopnea event; Stage 2: classify it", "Done", "Two-stage pipeline (notebook sections 5–7)"],
  ["Output probabilities plus “indeterminate”, not a hard label", "Done", "Stage 2 with a confidence threshold set on training patients"],
  ["Three types: obstructive, central and mixed (OSASUD labels all three)", "Done", "OA / CA / MA throughout"],
  ["Combine events across the night", "Done", "Section 9: central apnea index per night"],
], W2, [1]);

const W3 = [3000, 1300, 4726];
const t3 = table(["Dataset", "Status", "Reason"], [
  ["MESA Sleep (raw PPG at 256 Hz)", "No access", "Needs an NSRR data-access request"],
  ["MrOS Sleep, Cleveland Family Study, HCHS/SOL", "No access", "Same NSRR access requirement"],
  ["UCD Sleep Apnea Database (PhysioNet)", "Limited use", "No PPG waveform (as samsung.pdf notes). Section 13: SpO₂-only typing within UCD reaches balanced accuracy 0.46; a model trained on OSASUD does not transfer (0.37)"],
  ["Simulated apnoea PPG (PhysioNet)", "Limited use", "For algorithm development, not validation (samsung.pdf). Section 13: PPG breathing rate within 0.23 breaths/min; breath holds detected only weakly (AUROC 0.71)"],
], W3, [1]);

const W4 = [3100, 1200, 1300, 1150, 2275];
const t4 = table(["Model and inputs", "Accuracy", "95% CI", "Balanced acc.", "Recall OA / CA / MA"], [
  "Wearable signals (Samsung's design)",
  ["E3: PPG + SpO₂, gradient boosting", "67.0%", "57.3–76.7%", "0.498", "0.85 / 0.34 / 0.30"],
  "Upper bounds with lab channels (not wearable)",
  ["E4: PPG + SpO₂ + effort belts, gradient boosting", "78.0%", "71.6–85.6%", "0.662", "0.89 / 0.73 / 0.37"],
  ["Lab channels, gradient boosting (105 features)", "83.4%", "78.7–88.8%", "0.749", "0.92 / 0.72 / 0.60"],
  ["Belts only, gradient boosting (new features)", "83.2%", "77.9–89.2%", "0.738", "0.92 / 0.73 / 0.56"],
  ["Lab channels, 1-D CNN on the raw signals", "87.7%", "84.8–91.5%", "0.829", "0.92 / 0.84 / 0.72"],
  ["Lab channels, gradient boosting + CNN", "85.7%", "82.1–90.4%", "0.782", "0.93 / 0.78 / 0.64"],
], W4, []);

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { size: 40, bold: true, color: "1F3864", font: FONT }, paragraph: { spacing: { after: 80 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, color: "1F3864", font: FONT }, paragraph: { spacing: { before: 280, after: 120 }, outlineLevel: 0 } },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1200, bottom: 1200, left: 1440, right: 1440 } } },
    children: [
      new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Samsung recommendations vs. the OSASUD dataset")] }),
      p([new TextRun({ text: "Status as of 16 December 2026", color: "444444", size: 20 })], { spacing: { after: 200 } }),
      p(["The four tables compare what samsung.pdf recommends with what the OSASUD dataset contains and what the project has done. ",
         "OSASUD has 30 stroke-unit patients with expert-labelled obstructive, central and mixed apneas. The model inputs are the PPG waveform and SpO₂ only; ",
         "two upper-bound checks also use lab channels (Table 4)."]),
      h1("1. Signals Samsung lists for a wearable model"),
      caption("Table 1. Samsung's suggested inputs and their availability in OSASUD"),
      t1,
      note("Green: available in OSASUD. Yellow: partly available. Red: not available."),
      h1("2. Method Samsung suggests"),
      caption("Table 2. Samsung's suggested method and its status"),
      t2,
      h1("3. Datasets Samsung recommends"),
      caption("Table 3. Recommended datasets (none of them is OSASUD)"),
      t3,
      note("Yellow: used in part (section 13). Red: no data access."),
      h1("4. Why Samsung's caution about breathing effort matters"),
      caption("Table 4. Typing accuracy on the same 2,772 expert-marked apneas: wearable signals vs lab channels"),
      t4,
      note("Same 5 patient-wise folds for every row; always answering obstructive gives 65.4%. Intervals: 1,000 patient resamples. Lab channels: nasal airflow, thorax and abdomen belts, snoring, body position and SpO₂ (no PPG). The scorers labelled the events from these channels, so these rows are upper bounds for OSASUD, not wearable results (notebook sections 11 and 14)."),
      p(["samsung.pdf warns that a wearable sees breathing effort only indirectly, which is why it treats PPG-derived respiration as a cue that ",
         "\u201cisn't sufficiently reliable by itself\u201d. Table 4 shows the size of that gap: with PPG and SpO₂ the feature model types 67% of apneas correctly (no wearable model in the notebook passes 70.4%), ",
         "while a 1-D CNN given the lab channels reaches 87.7%, with central recall 0.84 instead of 0.34 and mixed recall 0.72 instead of 0.30. ",
         "The three types can be learned from 30 patients once airflow and effort are measured directly, so the wearable shortfall comes from the signals, not from the models."]),
      h1("Summary"),
      p(["Everything in samsung.pdf that OSASUD can support is done (heart-rate variability and pulse shape in section 12; whole-night ODI, the UCD database and the simulated apnoea dataset in section 13). ",
         "The gaps are pulse arrival time (needs ECG), the IMU signals (OSASUD has no accelerometer, and body position is excluded as an input) and the large NSRR datasets (no access). ",
         "With PPG and SpO₂ typing stays at 67–70%; only the lab channels, which a watch or ring does not have, take it above 80% (87.7%, Table 4)."]),
    ],
  }],
});
Packer.toBuffer(doc).then(buf => fs.writeFileSync(OUT, buf));
