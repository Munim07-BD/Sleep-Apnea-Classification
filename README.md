# Sleep apnea event classification

This project studies whether wearable signals can distinguish obstructive, central, and mixed apnea in a suspected respiratory event. The planned classifier can return *indeterminate* when the signals do not support a subtype. The repository contains the research plan and Python scripts for preparing the datasets. [Implementation plan](implementation%20plan.md) · [Project description](Project%20goal.docx)

## Dataset downloads

Place each download at the path shown below, relative to the repository root. The links point to the publishers so that users can obtain the original files and their terms of use.

| Dataset | Local path expected by the scripts | Official download |
| --- | --- | --- |
| OSASUD, the primary development dataset | `dataset_OSAS.pickle` | [Main dataset file on Figshare](https://springernature.figshare.com/articles/dataset/Main_dataset_file/19214289) |
| St. Vincent’s / University College Dublin Sleep Apnea Database | `ucddb-1.0.0/files/` containing `RECORDS` and `SubjectDetails.xls` | [PhysioNet, version 1.0.0](https://physionet.org/content/ucddb/1.0.0/#files-panel) |
| Apnea-ECG Database | `apnea-ecg-1.0.0/apnea-ecg-database-1.0.0/` containing `RECORDS` | [PhysioNet, version 1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/#files-panel) |
| Respiratory and Pulse Oximetry Waveforms from Healthy Adults During Simulated Apnoea Events | `respiratory and pulse oximetry waveforms from healthy adults during simulated apnoeaevents/` containing `Demographic_Data.csv` | [PhysioNet, version 1.0.0](https://physionet.org/content/respiratory-oximetry-apnoea/1.0.0/#files-panel) |
| You Snooze You Win, PhysioNet/CinC Challenge 2018 | `challenge-2018-1.0.0/` containing `test/`, `training/`, and `age-sex.csv` | [PhysioNet download options](https://physionet.org/content/challenge-2018/1.0.0/#files-panel) · [SHA-256 checksums](https://physionet.org/files/challenge-2018/1.0.0/SHA256SUMS.txt) |

For the complete 2018 recordings, use one of the command-line download methods on the PhysioNet page. The small ZIP on that page contains supporting files. PhysioNet lists the full release at **266.6 GB**. [Challenge 2018 files](https://physionet.org/content/challenge-2018/1.0.0/#files-panel)

The `little files/` folder contains the MESA data dictionary and ChatPPG reference tables used by the extraction scripts. The two cognitive-impairment diagnosis CSVs come from a separate 2026 challenge and are available from the organizer under its data-use terms. [MESA data dictionary](https://sleepdata.org/datasets/mesa/files/datasets) · [ChatPPG dataset index](https://chatppg.com/research/datasets) · [2026 challenge data access](https://moody-challenge.physionet.org/2026/#data-access)

## Extract the data

Run the relevant command from the repository root after downloading its inputs. The scripts write their outputs under `extracted_data/`.

| Inputs | Command |
| --- | --- |
| OSASUD | `python scripts/osasud_extract.py` |
| OSASUD, full Phase 1-2 pipeline (events, QC, PPG surrogates, folds, data audit) | `python osasud_pipeline/scripts/run_all.py` ([details](osasud_pipeline/README.md)) |
| UCD and Apnea-ECG | `python scripts/categorize_and_extract.py` |
| Simulated apnoea, 2018 challenge test recordings, and reference tables | `python scripts/extract_extra_datasets.py` |

## Build the reports

The Word reports and `reports/outcome_results.txt` are built from the notebook outputs by the scripts in `scripts/reports/` ([details](scripts/reports/README.md)).
