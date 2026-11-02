"""W35: run the W3 differential-sensitivity construction for RoMa-Ω only.

Same construction, frames and metric code as
experiments/matchers/differential_sensitivity.py; only the candidate list and
the output path change.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "experiments", "matchers"))

spec = importlib.util.spec_from_file_location(
    "w3_differential",
    os.path.join(REPO, "experiments", "matchers", "differential_sensitivity.py"))
w3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w3)

w3.CANDIDATES = [("roma_omega", "RoMa-Ω (overlap>=0.05)",
                  {"grid_stride": 8, "certainty_threshold": 0.05,
                   "setting": "precise"})]
w3.OUT = os.path.join(HERE, "w35_differential.json")

if __name__ == "__main__":
    w3.main()
