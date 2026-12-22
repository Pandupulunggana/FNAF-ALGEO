# Panoramic office view for an FNaF-inspired game

Code for the IF2123 paper "Simulating FNaF Panoramic Office Views Using Euclidean Vectors and Cylindrical Projection"
(rotor vs. quaternion vs. rotation matrix).  The office image is drawn by code, no game assets are used.

## Files
- `panorama_core.py`    source image, viewing vectors, the three rotation operators, cylindrical projection, equations (11) and (12)
- `run_experiments.py`  all experiments of the paper, writes `results.json` and the figures in `figs/`
- `panorama_demo.py`    interactive pygame demo (mouse pans, click presses a button)

## Install and run
    pip install numpy pillow matplotlib pygame
    python run_experiments.py          # about one minute, prints the tables
    python panorama_demo.py            # interactive demo (keys are listed at the top of the file)
    python panorama_demo.py --selftest # automatic check without a window

Accuracy results do not depend on the machine.  The timing results do, so run `run_experiments.py`
on your own computer and report your own numbers.
