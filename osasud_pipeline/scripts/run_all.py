"""Rebuild everything from dataset_OSAS.pickle with one command (plan Phase 2 "done when").

    python osasud_pipeline/scripts/run_all.py                  # all steps
    python osasud_pipeline/scripts/run_all.py --skip-convert   # reuse data/interim/continuous (skips ~5 min)
    python osasud_pipeline/scripts/run_all.py --with-waveforms # also write the notebook's 1.2 GB waveform array
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import step1_convert  # noqa: E402
import step2_ppg  # noqa: E402
import step3_events  # noqa: E402
import step4_windows60  # noqa: E402
import step5_audit  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--with-waveforms", action="store_true")
    a = ap.parse_args()
    steps = [] if a.skip_convert else [("1 convert pickle", step1_convert.main)]
    steps += [("2 PPG processing", step2_ppg.main), ("3 events, QC, folds", step3_events.main),
              ("4 60 s windows", lambda: step4_windows60.main(a.with_waveforms)), ("5 audit", step5_audit.main)]
    for name, fn in steps:
        t = time.time()
        print(f"== step {name}")
        fn()
        print(f"   done in {time.time() - t:.0f} s")
