# Report scripts

These scripts turn the outputs of the OSASUD notebook (`colab/osasud_two_stage_pipeline.ipynb`) into the files in `reports/`.
Run them from the repository root after the notebook has written its CSV files to `outputs/two_stage/`.

| Script | What it makes | Command |
|---|---|---|
| `make_results.py` | `reports/outcome_results.txt` and a JSON file of the result tables | `python scripts/reports/make_results.py . results.json` |
| `make_docx.js` | `reports/Sleep_Apnea_Classification_Results.docx` (reads the JSON from the step above) | `node scripts/reports/make_docx.js results.json reports/Sleep_Apnea_Classification_Results.docx` |
| `so_far.js` | `reports/So_Far_Work_Done.docx` (progress report; text is written in the script) | `node scripts/reports/so_far.js reports/So_Far_Work_Done.docx` |
| `samsung_vs_osasud.js` | `Samsung vs OSASUD.docx` (what samsung.pdf asks for against what OSASUD has; text is written in the script) | `node scripts/reports/samsung_vs_osasud.js "reports/Samsung vs OSASUD.docx"` |
| `to_ipynb.py` | `colab/osasud_two_stage_pipeline.ipynb` from its source `colab/osasud_two_stage_pipeline.py` (edit the `.py`, then rebuild the notebook) | `python scripts/reports/to_ipynb.py colab/osasud_two_stage_pipeline.py colab/osasud_two_stage_pipeline.ipynb` |

The Node scripts need the `docx` package. Install it once with `npm install --prefix scripts/reports`.

`outputs/` is not in Git, because it holds patient-level data, so `make_results.py` only works on a machine that has run the notebook.
