"""
Runs the whole evaluation and writes results/report.html.

    python3 run_all.py            everything that can run on this computer
    python3 run_all.py --quick    skip the slow parts (face robustness, cross-validation, phone robustness, occlusion)

The phone part needs the labelled photos in project_monitor/labeling. Without them it falls back to
the saved scores in results/scores (phone_from_scores.py), and the report says what was skipped.
"""
import argparse
import os
import subprocess
import sys

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    print("\n>>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, *args], cwd=HERE)
    if r.returncode:
        print(f"   (stopped with code {r.returncode}, continuing with the rest)")
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    # Model 2: face check (public ORL + Yale faces in project_DSP)
    if a.quick:
        run("face_eval.py", "run")
        run("face_eval.py", "analyze")
    else:
        run("face_eval.py", "all")

    # Model 1: phone detector
    run("phone_from_scores.py")
    photos = os.path.join(C.MONITOR, "labeling")
    if os.path.isdir(photos):
        stages = ["score", "hashes", "analyze"] if a.quick else ["all"]
        for s in stages:
            run("phone_eval.py", s)
    else:
        print(f"\nNo labelled photos at {photos}: box-level metrics, photo statistics, robustness and occlusion are skipped.")

    run("build_report.py")
    print("\nDone. Open", os.path.join(C.RESULTS, "report.html"))


if __name__ == "__main__":
    main()
