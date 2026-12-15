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
  ["Body position", "Partly", "A lab body-position channel exists; no wrist or ring IMU", "Not used: the project goal excludes position as an input"],
  ["Movement / arousals", "No", "No accelerometer and no EEG", "Not possible"],
  ["Breathing motion from the IMU", "No", "No accelerometer", "Not possible"],
  "Extra respiratory-effort sensor",
  ["Chest and abdomen effort belts", "Yes", "Thorax and abdomen belts, 10 Hz", "E4, as an upper bound only (never a wearable input)"],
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
      p(["The three tables compare what samsung.pdf recommends with what the OSASUD dataset contains and what the project has done. ",
         "OSASUD has 30 stroke-unit patients with expert-labelled obstructive, central and mixed apneas. The model inputs are the PPG waveform and SpO₂ only."]),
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
      h1("Summary"),
      p(["Everything in samsung.pdf that OSASUD can support is done (heart-rate variability and pulse shape in section 12; whole-night ODI, the UCD database and the simulated apnoea dataset in section 13). ",
         "The gaps are pulse arrival time (needs ECG), the IMU signals (OSASUD has no accelerometer, and body position is excluded as an input) and the large NSRR datasets (no access)."]),
    ],
  }],
});
Packer.toBuffer(doc).then(buf => fs.writeFileSync(OUT, buf));
