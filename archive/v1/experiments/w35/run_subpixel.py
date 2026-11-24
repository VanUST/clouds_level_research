"""W35: run the W3 sub-pixel construction for RoMa-Ω only.

The construction, shifts, frame selection and metric code are the ones in
experiments/matchers/subpixel_accuracy.py; this wrapper changes only the
candidate list and the output path, so the number is comparable with the
cached RoMa v1 rows in that file's JSON.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "experiments", "matchers"))

spec = importlib.util.spec_from_file_location(
    "w3_subpixel", os.path.join(REPO, "experiments", "matchers", "subpixel_accuracy.py"))
w3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w3)

w3.CANDIDATES = [("roma_omega", "RoMa-Ω (overlap>=0.05)",
                  {"grid_stride": 8, "certainty_threshold": 0.05,
                   "setting": "precise"})]
w3.OUT = os.path.join(HERE, "w35_subpixel.json")

if __name__ == "__main__":
    w3.main()
