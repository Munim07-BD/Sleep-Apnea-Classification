"""Step 5: Phase 1 data audit (plan deliverable reports/data_audit.md) and event plots.

Contents: columns/dtypes/encodings/missing values, samples per row, time continuity, event table vs the
official notebook's per-patient table, counts by type and patient, durations, PPG/SpO2 coverage, QC,
go/no-go decision, folds, a PPG-respiration sanity check against the thorax belt, and 20 random events
per type plotted with PPG, PPGDR, SpO2, airflow and effort (reports/event_plots/, git-ignored).
"""
from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import resample_poly, welch  # noqa: E402

from common import (APNEA_TYPES, CONTINUOUS, INTERIM, NOTEBOOK, PPG_DIR, PROCESSED, REPORTS, SEED, SURR_FS,
                    patient_files)  # noqa: E402

TYPES = ["OA", "CA", "MA", "HYP", "NORMAL"]


def md(df: pd.DataFrame, index: bool = False) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def notebook_table() -> pd.DataFrame | None:
    """Per-patient apnea/hypopnea counts printed in the official notebook's output."""
    if not NOTEBOOK.exists():
        return None
    nb = json.loads(NOTEBOOK.read_text(encoding="utf8"))
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            txt = "".join(o.get("data", {}).get("text/plain", []))
            if "# apnea events" in txt:
                txt = txt.split("\n\n")[0]  # pandas prints wide tables in column blocks; counts are in the first
                rows = re.findall(r"^\s*\d+\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*\\?\s*$", txt, re.M)
                t = pd.DataFrame(rows, columns=["patient", "hours", "AHI", "apnea", "hypopnea"])
                t["patient_id"] = "p" + t["patient"].astype(int).map("{:02d}".format)
                return t.astype({"apnea": int, "hypopnea": int, "AHI": float})
    return None


def resp_sanity() -> pd.DataFrame:
    """Share of 64 s blocks where a surrogate's dominant 0.1-0.5 Hz frequency is within 0.03 Hz of the thorax belt's."""
    rows = []
    for f in patient_files(CONTINUOUS):
        z, p = np.load(f), np.load(PPG_DIR / f.name)
        n = len(z["event"])
        th = z["thorax"]
        if np.isnan(th).mean() > 0.5:
            continue
        th4 = resample_poly(np.nan_to_num(th).astype(float), 2, 5)[: n * SURR_FS]
        row = {"patient_id": str(z["patient"])}
        for k in ("ppgdr", "amp", "bw", "ibi"):
            for v in ("80", "25"):
                y = p[f"{k}_{v}"]
                agree = []
                for s in range(0, n * SURR_FS - 256, 256):
                    a, b = y[s:s + 256], th4[s:s + 256]
                    if np.isnan(a).any() or b.std() == 0:
                        continue
                    fr, pa = welch(a, SURR_FS, nperseg=256)
                    _, pb = welch(b - b.mean(), SURR_FS, nperseg=256)
                    band = (fr >= 0.1) & (fr <= 0.5)
                    agree.append(abs(fr[band][pa[band].argmax()] - fr[band][pb[band].argmax()]) <= 0.03)
                row[f"{k}_{v}"] = round(float(np.mean(agree)), 2) if agree else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_events(ev: pd.DataFrame) -> None:
    rng = np.random.default_rng(SEED)
    for t in TYPES:
        out = REPORTS / "event_plots" / t
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("*.png"):
            old.unlink()
        sub = ev[ev["type"] == t]
        for _, r in sub.iloc[rng.permutation(len(sub))[:20]].iterrows():
            z = np.load(PROCESSED / r["npz_file"])
            on, off = float(z["onset_in_window_s"]), float(z["offset_in_window_s"])
            rec = float(z["recovery_end_in_window_s"])
            fig, ax = plt.subplots(5, 1, figsize=(11, 9), sharex=True)
            tr = [("pleth", "PPG (raw, 80 Hz)"), ("ppgdr_80", "PPGDR (4 Hz)"), ("spo2_clean", "SpO2 (%)"),
                  ("flow", "Airflow (PSG)"), ("thorax", "Thorax / abdomen (PSG)")]
            for a, (k, lab) in zip(ax, tr):
                fs = float(z[f"{k}_fs"]) if f"{k}_fs" in z else (SURR_FS if k.startswith("ppgdr") else 1.0)
                y = z[k]
                a.plot(np.arange(len(y)) / fs, y, lw=0.7)
                if k == "thorax":
                    a.plot(np.arange(len(z["abdomen"])) / 10.0, z["abdomen"], lw=0.7, alpha=0.7)
                a.axvspan(on, off, color="tab:red", alpha=0.12)
                a.axvline(rec, color="grey", ls=":", lw=0.8)
                a.set_ylabel(lab, fontsize=8)
            ax[0].set_title(f"{r['event_id']}  {t}  {r['duration_s']} s  qc_pass={r['qc_pass']}  "
                            f"flags={r['quality_flags'] or '-'}", fontsize=9)
            ax[-1].set_xlabel("seconds from window start (shaded = event, dotted = end of 45 s recovery)")
            fig.tight_layout()
            fig.savefig(out / f"{r['event_id']}.png", dpi=80)
            plt.close(fig)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    audit = json.loads((INTERIM / "raw_audit.json").read_text())
    ev = pd.read_csv(PROCESSED / "events.csv")
    ev["quality_flags"] = ev["quality_flags"].fillna("")
    man = pd.read_csv(INTERIM / "signals_manifest.csv")
    real = ev[ev["type"] != "NORMAL"]
    L = ["# OSASUD data audit", "",
         "Generated by `osasud_pipeline/scripts/step5_audit.py`. Plan reference: Phase 1 (Weeks 1-2).", ""]

    # 1-3. raw structure
    L += ["## 1. Columns, types, label encodings, missing values", "",
          f"Rows: {audit['rows']:,} (one per second). Patients: {len(audit['patients'])}.", "",
          md(pd.DataFrame({"column": audit["columns"], "dtype": [audit["dtypes"][c] for c in audit["columns"]]})), "",
          "`event` values (seconds): " + ", ".join(f"{k}: {v:,}" for k, v in audit["event_values"].items()), "",
          f"`anomaly` equals `event != NONE` on every row: **{audit['anomaly_equals_event_not_none']}** "
          "(so it carries no extra information).", "",
          "Missing values in 1 Hz columns: " + ", ".join(f"{k}: {v:,}" for k, v in audit["scalar_missing"].items()),
          "", "## 2. Samples per row (waveform columns)", "",
          md(pd.DataFrame([{"column": c, "lengths (length: rows)": json.dumps(v),
                            "rows all NaN": audit["array_rows_all_nan"][c]}
                           for c, v in audit["samples_per_row"].items()])), "",
          "## 3. Time continuity", ""]
    cont = pd.DataFrame(audit["continuity"]).T
    L += [f"Missing seconds in total: {int(cont['missing_seconds'].sum())}; duplicate timestamps: "
          f"{int(cont['duplicate_timestamps'].sum())}; recordings not time-sorted in the pickle: "
          f"{int((~cont['was_sorted'].astype(bool)).sum())}.", ""]

    # 4. event table vs notebook
    counts = real.pivot_table(index="patient_id", columns="type", values="event_id", aggfunc="count",
                              fill_value=0).reindex(columns=["OA", "CA", "MA", "HYP"], fill_value=0)
    hours = man[man.signal_name == "spo2"].set_index("patient_id")["n_samples"] / 3600
    counts["hours"] = hours.round(2)
    counts["AHI"] = (counts[["OA", "CA", "MA", "HYP"]].sum(axis=1) / hours).round(1)
    nbt = notebook_table()
    L += ["## 4. Event table and cross-check with the official notebook", "",
          "Events = runs of identical per-second labels. Every event is preceded by "
          f"{(real['prev_label'].isin(['NONE', 'START'])).mean():.0%} NONE/start seconds "
          "(no back-to-back events of different type).", ""]
    if nbt is not None:
        cmp_ = counts.join(nbt.set_index("patient_id")[["apnea", "hypopnea", "AHI"]], rsuffix="_notebook")
        cmp_["apnea_ours"] = cmp_[["OA", "CA", "MA"]].sum(axis=1)
        ok_a = (cmp_["apnea_ours"] == cmp_["apnea"]).all()
        ok_h = (cmp_["HYP"] == cmp_["hypopnea"]).all()
        L += [f"Apnea counts match the notebook for all patients: **{ok_a}**; hypopnea counts: **{ok_h}**.", ""]
        bad = cmp_[(cmp_["apnea_ours"] != cmp_["apnea"]) | (cmp_["HYP"] != cmp_["hypopnea"])]
        if len(bad):
            L += [md(bad[["apnea_ours", "apnea", "HYP", "hypopnea"]], index=True), ""]
    else:
        L += ["(preprocess_dataset.ipynb not found; cross-check skipped)", ""]

    # 5. counts, durations, coverage
    tot = counts[["OA", "CA", "MA", "HYP"]].sum()
    L += ["## 5. Counts by type and patient", "", md(counts, index=True), "",
          "Totals: " + ", ".join(f"{k} {v}" for k, v in tot.items()), "",
          "### Duration (s) by type", "",
          md(real.groupby("type")["duration_s"].describe(percentiles=[.1, .5, .9]).round(1)
             .reindex(["OA", "CA", "MA", "HYP"]), index=True), "",
          "Longest events (check for merged events): " + ", ".join(
              f"{r.event_id} {r.type} {r.duration_s}s" for r in real.nlargest(5, "duration_s").itertuples()), ""]
    cov = man[man.signal_name.isin(["pleth", "spo2"])].pivot(index="patient_id", columns="signal_name",
                                                              values="missing_frac")
    flat = {}
    for f in patient_files(PPG_DIR):
        p = np.load(f)
        flat[f.stem] = round(float((p["qc_ppg_flat_s"] | p["qc_ppg_clipped_s"]).mean()), 4)
    cov["pleth_flat_or_clipped"] = pd.Series(flat)
    L += ["### PPG and SpO2 coverage (fraction of the night missing)", "", md(cov, index=True), ""]

    # 6. QC
    qc = ev.groupby("type").agg(events=("event_id", "size"), patients=("patient_id", "nunique"),
                                qc_pass=("qc_pass", "sum"), qc_pass_ppg=("qc_pass_ppg", "sum"),
                                qc_pass_spo2=("qc_pass_spo2", "sum"),
                                overlaps_neighbour=("overlaps_neighbour", "sum"),
                                massie_reject=("massie_reject", "sum")).reindex(TYPES)
    reasons = ev.assign(flag=ev["quality_flags"].fillna("").str.split(";")).explode("flag")
    reasons = reasons[reasons["flag"] != ""].pivot_table(index="type", columns="flag", values="event_id",
                                                         aggfunc="count", fill_value=0).reindex(TYPES)
    L += ["## 6. Quality control (plan Phase 2 rules)", "",
          "Analysis window = 30 s baseline + event + 45 s recovery. Fail if PPG missing > 10 %, PPG flat/clipped "
          "> 10 %, > 20 % of beats with interval outside 0.33-2.0 s, or SpO2 (outside 50-100 % = missing) "
          "missing > 10 % (SpO2 threshold is an assumption; the plan gives none). `massie_reject` = > 20 % "
          "irregular pulse intervals inside the event (Massie et al. 2023), reported but not applied.", "",
          md(qc, index=True), "", "Failure reasons (an event can have several):", "", md(reasons, index=True), ""]

    # 7. go/no-go
    usable = real[real["qc_pass"]]
    g = {t: (int((usable.type == t).sum()), int(usable.loc[usable.type == t, "patient_id"].nunique()))
         for t in APNEA_TYPES}
    ca_ok = g["CA"][0] >= 100 and g["CA"][1] >= 8
    ma_ok = g["MA"][0] >= 100 and g["MA"][1] >= 8
    decision = ("Proceed with three classes" if ca_ok and ma_ok else
                "OA vs CA primary; MA reported descriptively" if ca_ok else
                "Wait for / prioritise MESA; OSASUD for pipeline work and OA vs non-obstructive only")
    top2 = {t: usable[usable.type == t]["patient_id"].value_counts().head(2) for t in ("CA", "MA")}
    L += ["## 7. Go/no-go (plan table: CA and MA each >= 100 usable events from >= 8 patients)", "",
          md(pd.DataFrame([{"type": t, "usable events": n, "patients": k} for t, (n, k) in g.items()])), "",
          f"**Decision under the plan's rule: {decision}.**", "",
          "Concentration risk: " + "; ".join(
              f"{t} top-2 patients {', '.join(f'{i} ({v})' for i, v in s.items())} = "
              f"{s.sum() / max(1, g[t][0]):.0%}" for t, s in top2.items()), ""]

    # 8. folds
    L += ["## 8. Patient-wise outer folds (StratifiedGroupKFold, 5 folds, seed 42, QC-passing OA/CA/MA)", "",
          md(pd.read_csv(PROCESSED / "folds_check.csv")), "",
          "Patient-to-fold map: `data/processed/folds.csv` (fold -1 = no QC-passing apnea events).", ""]

    # 9. respiration sanity
    rs = resp_sanity()
    L += ["## 9. Sanity check: do PPG respiratory surrogates follow the thorax belt?", "",
          "Share of 64 s blocks where the surrogate's dominant 0.1-0.5 Hz frequency is within 0.03 Hz of the "
          "thorax belt's (whole night, all labels). Median over patients:", "",
          md(rs.drop(columns="patient_id").median().round(2).to_frame("median agreement").T), "",
          "This only checks breathing rate tracking during ordinary breathing; it does not show that the "
          "surrogates separate obstructive from central events.", ""]
    rs.to_csv(REPORTS / "resp_surrogate_check.csv", index=False)

    plot_events(ev)
    L += ["## 10. Visual check (plan Phase 1, item 6)", "",
          "20 random events per type are plotted in `reports/event_plots/<type>/` (git-ignored: patient "
          "signals). Each figure: raw PPG, PPGDR, SpO2, airflow, thorax/abdomen; the event is shaded. "
          "Review them to confirm that labels line up with the signals.", ""]
    (REPORTS / "data_audit.md").write_text("\n".join(L), encoding="utf8")
    print(f"Decision: {decision}")
    print("Wrote", REPORTS / "data_audit.md")


if __name__ == "__main__":
    main()
