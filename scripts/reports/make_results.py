import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, balanced_accuracy_score
from scipy.stats import pearsonr

root = sys.argv[1]
d = pd.read_csv(f"{root}/outputs/two_stage/detections_two_stage.csv", keep_default_na=False)
n = pd.read_csv(f"{root}/outputs/two_stage/night_summary.csv")
C = ["OA", "CA", "MA"]
N_TOTAL = {"OA": 2033, "CA": 588, "MA": 426, "HYP": 3561}
n_apnea_total = sum(N_TOTAL[c] for c in C)
is_ap = d.truth.isin(C)
out = {}

# variant summaries
summ, xt, perclass = {}, {}, {}
cols = C + ["NOT_APNEA", "INDET (quality)", "INDET (low confidence)"]
rows = C + ["HYP", "NONE"]
for v in "ABC":
    dec, why = d[f"decision_{v}"], d[f"reason_{v}"]
    o = np.where(dec != "INDETERMINATE", dec, "INDET (" + why.str.replace("_", " ") + ")")
    t = pd.crosstab(pd.Categorical(d.truth, rows), pd.Categorical(o, cols), dropna=False)
    t.index, t.columns = list(t.index), list(t.columns)
    xt[v] = t
    typed = dec.isin(C)
    yt, yp = d.truth[is_ap & typed], dec[is_ap & typed]
    p, r, f, s = precision_recall_fscore_support(yt, yp, labels=C, zero_division=0)
    perclass[v] = {c: dict(precision=p[i], recall=r[i], f1=f[i], n=int(s[i])) for i, c in enumerate(C)}
    summ[v] = dict(
        typed=typed[is_ap].mean(), n_det_ap=int(is_ap.sum()),
        f1=f1_score(yt, yp, labels=C, average="macro"),
        acc=(yt == yp).mean(), bal=balanced_accuracy_score(yt, yp), always_oa=(yt == "OA").mean(),
        correct=(is_ap & (dec == d.truth)).sum() / n_apnea_total,
        kept_out=(~typed[~is_ap]).mean(), n_nonap=int((~is_ap).sum()),
        false_calls=int((typed & ~is_ap).sum()), n_calls=int(typed.sum()),
        ca_ok=int(((d.truth == "CA") & (dec == "CA")).sum()))

# gate pass rates
gate_tau = {0: .19, 1: .20, 2: .15, 3: .13, 4: .25}
u = d[d.usable.astype(str) == "True"].copy()
u["passed"] = u["P_C(apnea)"].astype(float) >= u.fold.map(gate_tau)
gate = u.groupby("truth")["passed"].agg(["size", "sum", "mean"]).reindex(rows)

# night indices
night = []
for name, e, cs in [("AHI (Stage 1)", "AHI_expert", ["AHI_est"]), ("ODI3 (baseline)", "AHI_expert", ["ODI3"]),
                    ("OAI", "OAI_expert", ["OAI_A", "OAI_B", "OAI_C"]), ("CAI", "CAI_expert", ["CAI_A", "CAI_B", "CAI_C"]),
                    ("MAI", "MAI_expert", ["MAI_A", "MAI_B", "MAI_C"])]:
    night.append((name, [(pearsonr(n[e], n[c])[0], (n[e] - n[c]).abs().mean()) for c in cs]))
cai = {v: (int(((n.CAI_expert >= 5) & (n[f"CAI_{v}"] >= 5)).sum()), int(((n.CAI_expert < 5) & (n[f"CAI_{v}"] >= 5)).sum())) for v in "ABC"}

# ---------- text ----------
L = []
w = L.append
bar = "=" * 92
w(bar); w("SLEEP APNEA EVENT CLASSIFICATION FROM WEARABLE SIGNALS (PPG + SpO2) - OUTCOME RESULTS"); w(bar)
w("Dataset : OSASUD (30 patients, 961,357 seconds of overnight recording)")
w("Signals : finger PPG (80 Hz) and SpO2 (1 Hz) only (E4 and section 18: lab channels, as upper bounds)")
w("Pipeline: colab/osasud_two_stage_pipeline.ipynb (two stages, as in samsung.pdf)")
w("Validation: 5-fold patient-wise cross-validation (StratifiedGroupKFold, seed 42); every number")
w("            below is on held-out patients. Thresholds were chosen on training patients only.")
w("")
w("1. EVENTS IN THE DATASET AND HOW MANY HAVE USABLE PPG AND SpO2")
w("-" * 92)
w(f"{'Type':<22}{'Expert events':>15}{'Usable for typing':>20}{'Patients':>10}")
for c, nm, us, pt in [("OA", "Obstructive apnea", 1814, 27), ("CA", "Central apnea", 553, 24), ("MA", "Mixed apnea", 405, 15), ("HYP", "Hypopnea", None, 30)]:
    w(f"{nm:<22}{N_TOTAL[c]:>15,}{(f'{us:,}' if us else 'not typed'):>20}{pt:>10}")
w("Usable = PPG and SpO2 pass quality checks over 30 s before + event + 45 s after.")
w("")
w("2. STAGE 1 - DETECT A PROBABLE APNEA / HYPOPNEA EVENT")
w("-" * 92)
w("Per-second AUROC                     0.810")
w("Event-level sensitivity              0.664  (4,387 of 6,608 expert events found)")
w("Event-level precision                0.570  (3,771 of 6,615 detections overlap an expert event)")
w("Event-level F1                       0.613")
w("Sensitivity by type                  OA 0.641 | CA 0.714 | MA 0.803 | Hypopnea 0.652")
w("Threshold per fold                   0.200, 0.200, 0.175, 0.200, 0.175")
w("")
w("3. STAGE 2 ALONE - TYPE EXPERT-MARKED APNEAS (OA / CA / MA / INDETERMINATE)")
w("-" * 92)
w("Apneas given a type (not indeterminate)   88.3% of 2,772 usable apneas")
w("Macro-F1 on typed apneas                  0.507")
w("")
w("4. FULL PIPELINE (STAGE 1 -> STAGE 2) - THREE VARIANTS")
w("-" * 92)
w("A = samsung.pdf design: every Stage 1 detection is treated as a suspected apnea and typed OA/CA/MA.")
w("B = Stage 2 can also answer NOT_APNEA (4-class model).")
w("C = not-an-apnea gate tuned to keep >= 90% of central apneas, then variant A typing.")
w("All Stage 2 models are trained on the training patients' own Stage 1 detections, with flatness,")
w("persistence and periodicity features for central apneas.")
w("")
hdr = f"{'Metric':<50}{'A':>13}{'B':>13}{'C':>13}"
w(hdr); w("-" * len(hdr))
def row(label, f): w(f"{label:<50}" + "".join(f"{f(summ[v]):>13}" for v in "ABC"))
row(f"Detected apneas given a type (of {summ['A']['n_det_ap']:,})", lambda s: f"{s['typed']:.1%}")
row("Macro-F1 on typed apneas", lambda s: f"{s['f1']:.3f}")
row("Accuracy on typed apneas", lambda s: f"{s['acc']:.1%}")
row("  (always answering obstructive)", lambda s: f"{s['always_oa']:.1%}")
row("Balanced accuracy (chance 0.333)", lambda s: f"{s['bal']:.3f}")
row(f"Apneas detected and correctly typed (of {n_apnea_total:,})", lambda s: f"{s['correct']:.1%}")
row(f"Hypopneas/false alarms kept out (of {summ['A']['n_nonap']:,})", lambda s: f"{s['kept_out']:.1%}")
row("Apnea calls that are hypopneas/false alarms", lambda s: f"{s['false_calls']:,}/{s['n_calls']:,}")
row("Central apneas correctly typed CA", lambda s: f"{s['ca_ok']}")
w("")
w("Per-class results on typed, detected apneas (precision / recall / F1):")
w(f"{'Class':<8}" + "".join(f"{'Variant ' + v:>28}" for v in "ABC"))
for c in C:
    w(f"{c:<8}" + "".join(f"{perclass[v][c]['precision']:.2f} / {perclass[v][c]['recall']:.2f} / {perclass[v][c]['f1']:.2f}".rjust(28) for v in "ABC"))
w("")
w("5. VARIANT C - NOT-AN-APNEA GATE (held-out patients, usable detections)")
w("-" * 92)
w("Gate threshold per fold: 0.19, 0.20, 0.15, 0.13, 0.25")
w(f"{'Detection is really':<22}{'Detections':>12}{'Passed':>10}{'Share passed':>15}")
for r_, g in gate.iterrows():
    w(f"{r_:<22}{int(g['size']):>12,}{int(g['sum']):>10,}{g['mean']:>15.1%}")
w("")
w("6. CONFUSION TABLES (rows = what the detection really is, columns = pipeline output)")
w("-" * 92)
short = ["OA", "CA", "MA", "NOT_APNEA", "IND qual", "IND low"]
for v, t in [("A", "Variant A"), ("B", "Variant B"), ("C", "Variant C")]:
    w(t)
    w(f"{'':<8}" + "".join(f"{s:>11}" for s in short))
    for r_ in rows:
        w(f"{r_:<8}" + "".join(f"{int(x):>11,}" for x in xt[v].loc[r_].values))
    w("")
w("7. NIGHT-LEVEL INDICES vs EXPERT (30 patients, events per hour)")
w("-" * 92)
w(f"{'Index':<18}{'Variant A r / MAE':>22}{'Variant B r / MAE':>22}{'Variant C r / MAE':>22}")
for name, vals in night:
    if len(vals) == 1:
        w(f"{name:<18}{f'{vals[0][0]:.2f} / {vals[0][1]:.1f}':>22}{'-':>22}{'-':>22}")
    else:
        w(f"{name:<18}" + "".join(f"{f'{r:.2f} / {m:.1f}':>22}" for r, m in vals))
w("AHI and ODI3 do not depend on the variant (Stage 1 / oximetry only), so they have one value.")
w("AHI = apnea-hypopnea index, ODI3 = 3% oxygen desaturation index, OAI/CAI/MAI = obstructive/central/mixed")
w("apnea index; r = Pearson correlation, MAE = mean absolute error (events/h).")
w("")
w("Central apnea index >= 5/h (4 of 30 patients positive by expert):")
for v in "ABC":
    w(f"  Variant {v}: {cai[v][0]} of 4 positives found, {cai[v][1]} false positives")
w("")
mc = pd.read_csv(f"{root}/outputs/two_stage/model_comparison_expert_events.csv")
w("8. MODEL COMPARISON ON EXPERT-MARKED APNEAS (OSASUD Classification Plan: M1 vs M2, phase thirds)")
w("-" * 92)
w("Train and test on the 2,772 usable expert-marked apneas, same 5 patient folds. Every apnea gets a subtype;")
w("coverage and the last column are for the run that may answer indeterminate. Always answering obstructive:")
w("accuracy 65.4%, balanced accuracy 0.333. Plan target: >= 80% on every metric, coverage >= 70%.")
w("")
w(f"{'Model':<22}{'Features':<16}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'P MA':>7}{'Cover':>7}{'F1 typ':>8}")
for _, q in mc.iterrows():
    w(f"{q['model']:<22}{q['features']:<16}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['precision MA']:>7.3f}"
      f"{q['coverage (with indeterminate)']:>7.3f}{q['macro-F1 on typed']:>8.3f}")
w("R = recall, P = precision, Cover = share given a subtype when indeterminate is allowed.")
w("")
sb = pd.read_csv(f"{root}/outputs/two_stage/signal_baselines_expert_events.csv")
sbd = pd.read_csv(f"{root}/outputs/two_stage/signal_baselines_bootstrap.csv", index_col=0)
w("9. SIGNAL BASELINES ON EXPERT-MARKED APNEAS (implementation plan.md: E1, E2 vs E3)")
w("-" * 92)
w("Same apneas, folds and typing model (gradient boosting) as section 8; only the inputs change.")
w("E1 = SpO2 features only (10 + event duration), E2 = PPG features only (33 + duration), E3 = both (44).")
w("")
w(f"{'Experiment':<20}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'P MA':>7}{'Cover':>7}{'F1 typ':>8}")
for _, q in sb.iterrows():
    w(f"{q['experiment']:<20}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['precision MA']:>7.3f}"
      f"{q['coverage (with indeterminate)']:>7.3f}{q['macro-F1 on typed']:>8.3f}")
w("")
w("Gain from using both signals (mean [95% CI], 1,000 bootstrap resamples of patients):")
for k, q in sbd.iterrows():
    w(f"  {k}:  balanced accuracy {q['balanced accuracy difference']}   macro-F1 {q['macro-F1 difference']}")
w("")
e7 = pd.read_csv(f"{root}/outputs/two_stage/e7_obstructive_vs_central.csv")
e7d = pd.read_csv(f"{root}/outputs/two_stage/e7_bootstrap.csv", index_col=0)
w("10. E7: OBSTRUCTIVE VS CENTRAL ONLY, MIXED APNEAS LEFT OUT (implementation plan.md)")
w("-" * 92)
w("The 2,367 obstructive and central apneas among the usable expert-marked apneas (1,814 OA, 553 CA), same")
w("folds, inputs and model settings. Always answering obstructive: accuracy 76.6%, balanced accuracy 0.500.")
w("")
w(f"{'How the OA and CA apneas are typed':<50}{'Acc':>6}{'BalAcc':>8}{'R OA':>7}{'R CA':>7}{'P CA':>7}{'F1 CA':>7}{'AUC':>7}")
for _, q in e7.iterrows():
    w(f"{q['scoring']:<50}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}"
      f"{q['precision CA']:>7.3f}{q['F1 CA']:>7.3f}{q['AUC (CA vs OA)']:>7.3f}")
q = e7.iloc[2]
w(f"E7 with indeterminate allowed: {q['coverage (with indeterminate)']:.1%} typed, macro-F1 on typed {q['macro-F1 on typed']:.3f}.")
w("E7 minus the 3-class model with the mixed option removed (mean [95% CI], 1,000 patient resamples):")
for k, q in e7d.iterrows():
    w(f"  {k}: {q['mean']:+.3f} [{q['95% CI low']:+.3f}, {q['95% CI high']:+.3f}]")
w("")
dm = pd.read_csv(f"{root}/outputs/two_stage/deep_models_expert_events.csv")
dmd = pd.read_csv(f"{root}/outputs/two_stage/deep_models_bootstrap.csv", index_col=0)
import re
dmd["false MA predictions"] = dmd["false MA predictions"].map(lambda t: re.sub(r"[+-]?\d+\.\d+", lambda m: f"{float(m.group()):+.0f}", t))
w("11. DEEP MODELS M3-M6 (OSASUD Classification Plan, section 6; main comparison M5 vs M6)")
w("-" * 92)
w("Same 2,772 apneas and folds. Input for every model: a fixed 165 s window (30 s before onset to 135 s after),")
w("PPG at 25 Hz + SpO2 + PPG-valid mask. Only M6 gets the phase of every second (baseline, event thirds,")
w("recovery). Control: M5 + a single 'inside the event' channel. Same training budget for all; settings,")
w("epochs and indeterminate threshold chosen on validation patients; 5 seeds averaged.")
w("")
w(f"{'Model':<40}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'P MA':>7}{'FalseMA':>8}{'Cover':>7}")
for _, q in dm.iterrows():
    w(f"{q['model']:<40}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}{q['recall OA']:>7.3f}"
      f"{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['precision MA']:>7.3f}{int(q['false MA predictions']):>8d}"
      f"{q['coverage (with indeterminate)']:>7.3f}")
w("Spread over the 5 seeds (recall MA / false MA predictions):")
for _, q in dm.dropna(subset=["recall MA, 5 seeds"]).iterrows():
    w(f"  {q['model']:<40}{q['recall MA, 5 seeds']:>12} / {q['false MA, 5 seeds']}")
w("Differences (mean [95% CI], 1,000 patient resamples):")
for k, q in dmd.iterrows():
    w(f"  {k}: recall MA {q['recall MA']}, false MA {q['false MA predictions']}, macro-F1 {q['macro-F1']}")
w("")
m7 = pd.read_csv(f"{root}/outputs/two_stage/m7_ensemble.csv")
m7c = pd.read_csv(f"{root}/outputs/two_stage/m7_calibration.csv", index_col=0)
m7d = pd.read_csv(f"{root}/outputs/two_stage/m7_bootstrap.csv", index_col=0)
m7d["false MA predictions"] = m7d["false MA predictions"].map(lambda t: re.sub(r"[+-]?\d+\.\d+", lambda m: f"{float(m.group()):+.0f}", t))
w("12. M7: GRADIENT BOOSTING + PHASE-AWARE DEEP MODEL (OSASUD Classification Plan, sections 6 and 7)")
w("-" * 92)
w("M2 and M6 probabilities averaged with equal weights, on the same 2,772 apneas and folds. Calibration")
w("fitted on validation patients, checked on test patients (class-balanced log loss; uniform guess 1.099):")
w(f"{'Model':<40}{'uncalibrated':>13}{'temperature':>13}{'Platt':>8}")
for k, q in m7c.iterrows():
    w(f"{k:<40}{q['uncalibrated']:>13.3f}{q['temperature']:>13.3f}{q['Platt']:>8.3f}")
w("")
w(f"{'Model':<40}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'P MA':>7}{'FalseMA':>8}{'Cover':>7}{'LogL':>7}")
for _, q in m7.iterrows():
    w(f"{q['model']:<40}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}{q['recall OA']:>7.3f}"
      f"{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['precision MA']:>7.3f}{int(q['false MA predictions']):>8d}"
      f"{q['coverage (with indeterminate)']:>7.3f}{q['balanced log loss']:>7.3f}")
for _, q in m7.dropna(subset=["M2 weight per fold"]).iterrows():
    if "validation" in q["model"]:
        w(f"M2 weight chosen on validation patients, per fold: {q['M2 weight per fold']}")
w("Differences (mean [95% CI], 1,000 patient resamples):")
for k, q in m7d.iterrows():
    w(f"  {k}: balanced accuracy {q['balanced accuracy']}, macro-F1 {q['macro-F1']}, recall MA {q['recall MA']}, false MA {q['false MA predictions']}")
w("")
op = pd.read_csv(f"{root}/outputs/two_stage/optuna_expert_events.csv")
opp = pd.read_csv(f"{root}/outputs/two_stage/optuna_params.csv")
opd = pd.read_csv(f"{root}/outputs/two_stage/optuna_bootstrap.csv", index_col=0)
opd["false MA predictions"] = opd["false MA predictions"].map(lambda t: re.sub(r"[+-]?\d+\.\d+", lambda m: f"{float(m.group()):+.0f}", t))
w("13. OPTUNA TUNING (OSASUD Classification Plan, section 7)")
w("-" * 92)
w("One Optuna study per outer fold on that fold's validation patients only. M2: 50 trials per fold;")
w("M5, M6 and the event-mask control: 20 trials per fold each (learning rate 1e-4-1e-3, dropout 0.2-0.5,")
w("batch 16/32/64, weighted cross-entropy or focal loss), then 5 seeds. First trial = previous settings.")
w("")
w(f"{'Model':<40}{'Settings':<15}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R CA':>7}{'R MA':>7}{'P MA':>7}{'FalseMA':>8}")
for _, q in op.iterrows():
    w(f"{q['model']:<40}{q['settings']:<15}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['precision MA']:>7.3f}{int(q['false MA predictions']):>8d}")
w("Validation macro-F1, previous settings -> best trial (mean over folds):")
for m_, g in opp.groupby("model", sort=False):
    w(f"  {m_:<40}{g['default validation macro-F1'].mean():.3f} -> {g['validation macro-F1'].mean():.3f}")
dp = opp.dropna(subset=["lr"])
if len(dp):
    w("Deep settings chosen per fold (learning rate / dropout / batch / loss):")
    for m_, g in dp.groupby("model", sort=False):
        w(f"  {m_}: " + "; ".join(f"{r.lr:.0e}/{r.dropout:.2f}/{int(r.batch)}/{r.loss}" for r in g.itertuples()))
w("Differences (mean [95% CI], 1,000 patient resamples):")
for k, q in opd.iterrows():
    w(f"  {k}: balanced accuracy {q['balanced accuracy']}, macro-F1 {q['macro-F1']}, recall MA {q['recall MA']}, false MA {q['false MA predictions']}")
w("")
e5s = pd.read_csv(f"{root}/outputs/two_stage/e5_signals.csv", index_col=0)
e5u = pd.read_csv(f"{root}/outputs/two_stage/e5_usable_events.csv", index_col=0)
e5t = pd.read_csv(f"{root}/outputs/two_stage/e5_expert_events.csv")
e5d = pd.read_csv(f"{root}/outputs/two_stage/e5_bootstrap.csv", index_col=0)
e5p = pd.read_csv(f"{root}/outputs/two_stage/e5_pipeline.csv", index_col=0)
w("14. E5: THE WHOLE PIPELINE WITH PPG AT 25 Hz (implementation plan.md)")
w("-" * 92)
w("Raw PPG resampled 80 -> 25 Hz with an anti-alias filter (resample_poly 5/16), then pulse detection, quality")
w("checks, Stage 1 and Stage 2 rerun. SpO2, labels, folds and model settings unchanged.")
w("")
med = e5s.median()
w(f"Clean PPG seconds (median per night): 80 Hz {med['clean PPG seconds, 80 Hz']:.1%}, 25 Hz {med['clean PPG seconds, 25 Hz']:.1%}")
w(f"Beats found at 25 Hz / at 80 Hz (median per night): {med['beats found, 25 / 80 Hz']:.3f}")
w(f"Pulse rate, 25 vs 80 Hz (median per night of the median absolute difference): {med['pulse rate difference (median abs., bpm)']:.2f} bpm")
w(f"Usable for typing (80 Hz -> 25 Hz): " + ", ".join(f"{t} {int(q['usable at 80 Hz']):,} -> {int(q['usable at 25 Hz']):,}" for t, q in e5u.iterrows()))
w("")
w("Same 2,772 expert-marked apneas and folds:")
w(f"{'Experiment':<24}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'P MA':>7}{'Cover':>7}{'F1 typ':>8}")
for _, q in e5t.iterrows():
    w(f"{q['experiment']:<24}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['precision MA']:>7.3f}"
      f"{q['coverage (with indeterminate)']:>7.3f}{q['macro-F1 on typed']:>8.3f}")
w("Differences (mean [95% CI], 1,000 patient resamples):")
for k, q in e5d.iterrows():
    w(f"  {k}: balanced accuracy {q['balanced accuracy']}, macro-F1 {q['macro-F1']}, recall CA {q['recall CA']}, recall MA {q['recall MA']}")
w("")
w("Full pipeline (variant C for typing and indices):")
w(f"{'':<44}{'80 Hz':>10}{'25 Hz':>10}")
for k, q in e5p.iterrows():
    w(f"{k:<44}{q['80 Hz']:>10}{q['25 Hz']:>10}")
w("")
e4t = pd.read_csv(f"{root}/outputs/two_stage/e4_expert_events.csv")
e4d = pd.read_csv(f"{root}/outputs/two_stage/e4_bootstrap.csv", index_col=0)
e4c = pd.read_csv(f"{root}/outputs/two_stage/e4_confusion.csv", index_col=[0, 1])
w("15. E4: THE EFFORT BELTS AS AN UPPER BOUND (implementation plan.md)")
w("-" * 92)
w("Thoracic and abdominal belts (10 Hz) added to E3 on the same 2,772 apneas and folds. Not a wearable signal:")
w("this shows how much typing would gain from a direct measure of breathing effort.")
w("")
w(f"{'Experiment':<24}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'P MA':>7}{'Cover':>7}{'F1 typ':>8}")
for _, q in e4t.iterrows():
    w(f"{q['experiment']:<24}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['precision MA']:>7.3f}"
      f"{q['coverage (with indeterminate)']:>7.3f}{q['macro-F1 on typed']:>8.3f}")
w("Differences (mean [95% CI], 1,000 patient resamples):")
for k, q in e4d.iterrows():
    w(f"  {k}: balanced accuracy {q['balanced accuracy']}, macro-F1 {q['macro-F1']}, recall CA {q['recall CA']}, recall MA {q['recall MA']}")
w("Confusion matrices (rows expert, columns predicted OA/CA/MA):")
for name in dict.fromkeys(e4c.index.get_level_values(0)):
    m = e4c.loc[name]
    w(f"  {name}: " + "; ".join(f"{t} " + "/".join(str(int(v)) for v in m.loc[t, ['OA', 'CA', 'MA']]) for t in ['OA', 'CA', 'MA']))
w("")
pit = pd.read_csv(f"{root}/outputs/two_stage/plan_items_expert_events.csv")
pic = pd.read_csv(f"{root}/outputs/two_stage/plan_items_class_coverage.csv", index_col=0)
pid_ = pd.read_csv(f"{root}/outputs/two_stage/plan_items_bootstrap.csv", index_col=0)
pis = pd.read_csv(f"{root}/outputs/two_stage/plan_items_patient_spread.csv", index_col=0)
pim_path = f"{root}/outputs/two_stage/plan_items_m6_vs_m5_per_patient.csv"
pim = pd.read_csv(pim_path) if os.path.exists(pim_path) else None
w("16. REMAINING ITEMS OF THE OSASUD CLASSIFICATION PLAN")
w("-" * 92)
w("M2 on the same 2,772 apneas and folds: pulse-rate variability and pulse shape added (plan section 4), and")
w("patient balancing (plan section 7: every patient counts the same within a type, or the square root of that).")
w("")
w(f"{'Experiment':<44}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'P MA':>7}{'Cover':>7}{'F1 typ':>8}")
for _, q in pit.iterrows():
    w(f"{q['experiment']:<44}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['precision MA']:>7.3f}"
      f"{q['coverage (with indeterminate)']:>7.3f}{q['macro-F1 on typed']:>8.3f}")
w("Differences (mean [95% CI], 1,000 patient resamples):")
for k, q in pid_.iterrows():
    w(f"  {k}: balanced accuracy {q['balanced accuracy']}, macro-F1 {q['macro-F1']}, recall CA {q['recall CA']}, recall MA {q['recall MA']}, false MA {q['false MA predictions']}")
w("Coverage per type with the indeterminate option (plan section 8):")
for k, q in pic.iterrows():
    w(f"  {k}: " + ", ".join(f"{c} {q[f'coverage {c}']:.1%}" for c in ("OA", "CA", "MA")))
w("Variation across patients, M2 (patients with >= 5 events of the type):")
for c, q in pis.iterrows():
    w(f"  {c}: {int(q['patients with >= 5 events'])} patients, median recall {q['median recall']+1e-9:.2f} (range {q['lowest']+1e-9:.2f}-{q['highest']+1e-9:.2f}), recall 0 in {int(q['patients with recall 0'])}")
if pim is not None:
    w("Mixed-apnea recall, M6 - M5 per patient (patients with >= 5 mixed apneas):")
    for st, g in pim.groupby("settings", sort=False):
        d = g["M6 - M5"]
        w(f"  {st}: {len(g)} patients, M6 better in {int((d > 0).sum())}, worse in {int((d < 0).sum())}, equal in {int((d == 0).sum())}, median {d.median():+.2f} (range {d.min():+.2f} to {d.max():+.2f})")
w("")
O2 = f"{root}/outputs/two_stage"
xo = pd.read_csv(f"{O2}/extra_odi_expert_events.csv")
xod = pd.read_csv(f"{O2}/extra_odi_bootstrap.csv", index_col=0)
xu = pd.read_csv(f"{O2}/extra_ucd_spo2_only.csv")
xuc = pd.read_csv(f"{O2}/extra_ucd_confusion_osasud_to_ucd.csv", index_col=0)
xsr = pd.read_csv(f"{O2}/extra_sim_breathing_rate.csv")
xsh = pd.read_csv(f"{O2}/extra_sim_breath_hold.csv")
w("17. THREE FURTHER CHECKS SUGGESTED BY SAMSUNG.PDF")
w("-" * 92)
w("(a) Whole-night ODI3 added to the E3 event features (M2, same 2,772 apneas and folds):")
w(f"{'Experiment':<44}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'Cover':>7}")
for _, q in xo.iterrows():
    w(f"{q['experiment']:<44}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['coverage (with indeterminate)']:>7.3f}")
for k, q in xod.iterrows():
    w(f"  {k}: balanced accuracy {q['balanced accuracy']}, macro-F1 {q['macro-F1']}, recall CA {q['recall CA']}, recall MA {q['recall MA']}")
w("")
w("(b) UCD Sleep Apnea Database (25 PSGs, no PPG waveform), core SpO2 features only, M2:")
w(f"{'Setting':<52}{'Events':>7}{'Acc':>6}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}  BalAcc 95% CI")
for _, q in xu.iterrows():
    w(f"{q['setting']:<52}{int(q['events']):>7}{q['accuracy']:>6.3f}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}  {q['balanced accuracy 95% CI']}")
w("  Trained on OSASUD, tested on UCD (rows expert, columns predicted OA/CA/MA): "
  + "; ".join(f"{t} " + "/".join(str(int(v)) for v in xuc.loc[t, ['OA', 'CA', 'MA']]) for t in ['OA', 'CA', 'MA']))
w("")
w("(c) Simulated apnoea (20 healthy adults, neck PPG): PPG-derived respiration (PDR) checks")
w("  Breathing rate in normal-breathing trials against the circuit pressure:")
for _, q in xsr.iterrows():
    w(f"    {q['settings']:<34}{q['PDR signal']:<6} median error {q['breathing rate, median abs. error (breaths/min)']:.2f}/min, "
      f"within 2/min {q['breathing rate within 2 breaths/min']:.0%} (heart rate off by "
      f"{q['heart rate from beats vs autocorrelation, median abs. difference (bpm)']:.1f} bpm)")
w("  Modulation during the breath hold against the 20 s before (normal trials: same seconds):")
for _, q in xsh.iterrows():
    w(f"    {q['settings']:<34}{q['PDR signal']:<24} drop in {q['share with a drop, hold']:.0%} of holds vs "
      f"{q['share with a drop, normal']:.0%} of normal, AUROC {q['AUROC (drop = breath hold)']:.2f} ({q['AUROC 95% CI']})")
w("")
lt = pd.read_csv(f"{O2}/lab_channels_expert_events.csv")
ld = pd.read_csv(f"{O2}/lab_channels_bootstrap.csv", index_col=0)
lc = pd.read_csv(f"{O2}/lab_channels_confusion.csv", index_col=[0, 1])
w("18. LAB CHANNELS: TYPING ACCURACY ABOVE 80% (not a wearable model)")
w("-" * 92)
w("Airflow, both belts, snoring, position and SpO2 (no PPG), same 2,772 expert apneas and 5 patient folds.")
w("These are the channels the scorers used, so this is an upper bound for OSASUD. Always obstructive: 65.4%.")
w("")
w(f"{'Model':<28}{'Acc':>7}{'Acc 95% CI':>14}{'BalAcc':>8}{'F1':>7}{'R OA':>7}{'R CA':>7}{'R MA':>7}{'Pat>=80%':>10}")
for _, q in lt.iterrows():
    w(f"{q['model']:<28}{q['accuracy']:>7.3f}{q['accuracy 95% CI']:>14}{q['balanced accuracy']:>8.3f}{q['macro-F1']:>7.3f}"
      f"{q['recall OA']:>7.3f}{q['recall CA']:>7.3f}{q['recall MA']:>7.3f}{q['patients with accuracy >= 80%']:>10}")
w("Differences (mean [95% CI], 1,000 patient resamples):")
for k, q in ld.iterrows():
    w(f"  {k}: accuracy {q['accuracy']}, balanced accuracy {q['balanced accuracy']}, macro-F1 {q['macro-F1']}, recall CA {q['recall CA']}, recall MA {q['recall MA']}")
w("Confusion (rows expert OA/CA/MA, columns predicted OA/CA/MA):")
for m in lt["model"]:
    w(f"  {m}: " + "; ".join(f"{t} " + "/".join(str(int(v)) for v in lc.loc[(m, t), ['OA', 'CA', 'MA']]) for t in ['OA', 'CA', 'MA']))
w("")
w("19. KEY FINDINGS")
w("-" * 92)
for s in [
 "- Stage 1 finds about two thirds of expert events; estimated AHI tracks the expert AHI (r = 0.84).",
 "- Central-apnea typing improved after training Stage 2 on Stage 1's detections and adding flatness,",
 "  persistence and periodicity features: in variant C, 110 detected central apneas are typed central",
 "  (was 19), central F1 0.41 (was 0.10), central apnea index r = 0.69 (was 0.51).",
 "- Trade-offs: mixed apnea index r fell from 0.83 to 0.76, and one patient",
 "  whose expert CAI is below 5/h is now flagged >= 5/h. Only 1 of the 4 patients with CAI >= 5/h is found.",
 "- Hypopneas remain hard to separate from apneas with PPG and SpO2 alone (76% pass the gate).",
 "- Plan M1 vs M2: Random Forest has higher plain accuracy (70.4% vs 67.0%) by answering obstructive",
 "  more often; balanced accuracy is about the same (0.51 vs 0.50). Phase thirds show the expected",
 "  pattern on average but do not raise mixed-apnea recall (RF 0.28 -> 0.24, GB 0.30 -> 0.29).",
 "- Signal baselines E1/E2: both signals together type best (macro-F1 0.514 vs 0.462 SpO2 only and",
 "  0.492 PPG only), but the patient-bootstrap intervals include zero, so with 30 patients PPG's added",
 "  value is not proven. PPG drives central-apnea recall (0.35 vs 0.29 SpO2 only); SpO2 alone finds the",
 "  most mixed apneas (0.39 vs 0.30 with both). In the full pipeline the central apnea index tracks the",
 "  expert with r = 0.70 using both signals, 0.54 PPG only and 0.43 SpO2 only (typing step only changed).",
 "- E7 (obstructive vs central only): training without mixed apneas barely helps (balanced accuracy",
 "  0.651 vs 0.640, interval includes zero; accuracy 77.9% vs 76.6% for always obstructive). Mixed apneas",
 "  are not the main problem: obstructive and central are hard to tell apart with these features.",
 "- Deep models M3-M6: all type worse than the feature model M2 (macro-F1 0.43-0.47 vs 0.514) and make",
 "  many more false mixed calls (368-526 vs 146). Main comparison: the phase-aware M6 does NOT improve",
 "  mixed recall over M5 (0.378 vs 0.494, difference -0.113 [-0.193, -0.019]); it makes fewer false mixed",
 "  calls (368 vs 526, -159 [-295, -41]), a trade of recall for precision. The control that only knows",
 "  the event boundaries makes the same trade and does not differ from M6, so the phase structure itself",
 "  adds nothing measurable. Seed-to-seed spread is large (M5 mixed recall 0.33-0.57).",
 "- M7 (M2 + M6, probabilities averaged): macro-F1 0.524 vs 0.514 for M2 alone, difference +0.008",
 "  [-0.013, +0.032], so no proven gain; mixed recall stays about 0.3. Clearly better than M6 alone",
 "  (+0.067 [+0.009, +0.132]). Calibration failed: on new patients every model is so overconfident that",
 "  a uniform guess has a lower log loss; temperature scaling flattens to uniform, Platt scaling hurts the",
 "  deep models. A weight tuned on validation patients favours the deep model and types worse (0.468).",
 "- Optuna (each fold tuned on its own validation patients): validation F1 rose everywhere, test gains were",
 "  small. Tuned M2 types no better (0.506 vs 0.514); it finds more mixed apneas (0.385 vs 0.304) but makes",
 "  about twice as many false mixed calls (298 vs 146). Deep models gain 0.01-0.04 and stay below M2. After",
 "  tuning, M6 finds as many mixed apneas as M5 (+0.024 [-0.113, +0.115]) with fewer false mixed calls",
 "  (-105 [-185, -37]), but against the event-mask control the trade is unchanged, so still no evidence",
 "  that phase structure helps. Tuned M7 has the best macro-F1 so far (0.533; +0.021 [-0.032, +0.078]",
 "  over tuned M2, not proven).",
 "- E5 (PPG at 25 Hz, a watch's rate): the signal hardly changes (same clean seconds and beats, pulse rate",
 "  0.4 bpm apart). Typing the same apneas is unchanged: balanced accuracy +0.001 [-0.013, +0.012], macro-F1",
 "  -0.001 [-0.017, +0.011]; central recall +0.034 [0.000, +0.071], mixed recall -0.022 [-0.055, +0.003].",
 "  Detection is unchanged. In the whole pipeline Stage 2 leaves more detections indeterminate (variant C",
 "  types 68% instead of 79%, macro-F1 on typed 0.510 vs 0.526), while the night indices hold (AHI r 0.85,",
 "  CAI r 0.74). 25 Hz looks sufficient; the indeterminate thresholds need checking on watch data.",
 "- E4 (effort belts added, an upper bound, not wearable): balanced accuracy 0.662 vs 0.498 (+0.166",
 "  [+0.082, +0.270]), accuracy 78.0% vs 67.0%. The gain is mostly central apneas (recall 0.73 vs 0.34;",
 "  +0.390 [+0.197, +0.562]); mixed recall barely moves (0.37 vs 0.30; +0.071 [-0.048, +0.259]). Most central",
 "  error comes from PPG/SpO2 seeing effort only indirectly; mixed apneas stay hard even with the belts.",
 "- Remaining plan items: pulse-rate variability and pulse shape add nothing (balanced accuracy -0.002",
 "  [-0.018, +0.009]; mixed recall -0.033 [-0.072, -0.008]). Patient balancing does not help either (-0.010",
 "  and -0.007, intervals include zero). E3 types 83% of obstructive but only 69% of central and mixed apneas,",
 "  so central and mixed events are withheld more often. Across patients, median recall is 0.88 obstructive,",
 "  0.24 central and 0.13 mixed. M6 vs M5 on mixed recall per patient: better in 1-2 of 9 patients, worse in",
 "  3-5, so the phase-aware model gives no consistent gain for mixed apneas.",
 "- Further samsung.pdf checks: whole-night ODI3 as an input slightly hurts (balanced accuracy -0.021",
 "  [-0.049, +0.003], macro-F1 -0.025 [-0.064, -0.001]). UCD (SpO2 only): trained and tested on UCD, balanced",
 "  accuracy 0.459 [0.353, 0.518], like OSASUD SpO2 only; trained on OSASUD and tested on UCD it does not transfer",
 "  (0.366 [0.345, 0.397]; 274 of 341 central apneas called obstructive). Simulated apnoea (neck PPG, healthy",
 "  adults): the PPG-baseline breathing signal gives the breathing rate well (median error 0.23/min) but detects",
 "  breath holds only weakly (AUROC 0.71 [0.62, 0.80]), as samsung.pdf warns.",
 "- Lab channels (airflow, belts, snoring, position, SpO2; not wearable): the 1-D CNN on the raw signals types",
 "  87.7% of the apneas correctly [84.8%, 91.5%] (balanced accuracy 0.829, macro-F1 0.822; recall OA 0.92, CA 0.84,",
 "  MA 0.72; 26 of 30 patients >= 80%). That is +0.209 [+0.138, +0.281] over E3 and +0.097 [+0.049, +0.141] over E4.",
 "  Gradient boosting on 105 lab features: 83.4% (belts only 83.2%). The types are learnable once effort and",
 "  airflow are measured directly; the wearable gap is a signal problem, not a model problem.",
 "- No wearable model (PPG + SpO2) is near the plan's 80% targets: central and mixed recall stay at about 0.3-0.4.",
]: w(s)
w(bar)
open(f"{root}/reports/outcome_results.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")

json.dump(dict(lt=lt.to_dict(orient='records'), ld=ld.reset_index().rename(columns={ld.index.name or 'index': 'pair'}).to_dict(orient='records'), xo=xo.to_dict(orient='records'), xod=xod.reset_index().rename(columns={xod.index.name or 'index': 'pair'}).to_dict(orient='records'), xu=xu.to_dict(orient='records'), xuc=xuc.reset_index().rename(columns={xuc.index.name or 'index': 'expert'}).to_dict(orient='records'), xsr=xsr.to_dict(orient='records'), xsh=xsh.to_dict(orient='records'), pit=pit.to_dict(orient='records'), pic=pic.reset_index().rename(columns={pic.index.name or 'index': 'experiment'}).to_dict(orient='records'), pid=pid_.reset_index().rename(columns={pid_.index.name or 'index': 'pair'}).to_dict(orient='records'), pis=pis.reset_index().rename(columns={pis.index.name or 'index': 'type'}).to_dict(orient='records'), pim=(pim.to_dict(orient='records') if pim is not None else []), e4t=e4t.to_dict(orient='records'), e4d=e4d.reset_index().rename(columns={e4d.index.name or 'index': 'pair'}).to_dict(orient='records'), e5s=e5s.median().to_dict(), e5u=e5u.reset_index().rename(columns={e5u.index.name or 'index': 'type'}).to_dict(orient='records'), e5t=e5t.to_dict(orient='records'), e5d=e5d.reset_index().rename(columns={e5d.index.name or 'index': 'pair'}).to_dict(orient='records'), e5p=e5p.reset_index().rename(columns={e5p.index.name or 'index': 'measure'}).astype(str).to_dict(orient='records'), op=op.astype(object).where(op.notna(), None).to_dict(orient='records'), opp=opp.astype(object).where(opp.notna(), None).to_dict(orient='records'), opd=opd.reset_index().rename(columns={opd.index.name or 'index': 'pair'}).to_dict(orient='records'), m7=m7.astype(object).where(m7.notna(), None).to_dict(orient='records'), m7c=m7c.reset_index().rename(columns={m7c.index.name or 'index': 'model'}).to_dict(orient='records'), m7d=m7d.reset_index().rename(columns={m7d.index.name or 'index': 'pair'}).to_dict(orient='records'), dm=dm.astype(object).where(dm.notna(), None).to_dict(orient='records'), dmd=dmd.reset_index().rename(columns={dmd.index.name or 'index': 'pair'}).to_dict(orient='records'), mc=mc.to_dict(orient='records'), sb=sb.to_dict(orient='records'), e7=e7.astype(object).where(e7.notna(), None).to_dict(orient='records'), e7d=e7d.reset_index().to_dict(orient='records'), sbd=sbd.reset_index().rename(columns={'index': 'pair'}).to_dict(orient='records'), summ={v: {k: (float(x) if not isinstance(x, int) else x) for k, x in s.items()} for v, s in summ.items()},
               perclass={v: {c: {k: float(x) for k, x in dd.items()} for c, dd in pc.items()} for v, pc in perclass.items()},
               gate={r_: [int(g['size']), int(g['sum']), float(g['mean'])] for r_, g in gate.iterrows()},
               night=[(nm, [[float(a), float(b)] for a, b in vals]) for nm, vals in night], cai=cai,
               xt={v: xt[v].astype(int).values.tolist() for v in "ABC"}),
          open(sys.argv[2], "w"), indent=1)
print("\n".join(L))
