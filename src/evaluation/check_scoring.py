"""Check that evaluate_corners.py scores correctly, using fake predictions whose right score we know.

Before trusting the scoring script on real detectors, we feed it 5 made-up "detectors" built from the
true corners. If it gives the expected score for each, the scoring script works.

    python -m src.evaluation.check_scoring
"""
import numpy as np

from src.dataset.chessred import true_corners
from src.evaluation.evaluate_corners import evaluate

truth = true_corners("val")
rng = np.random.default_rng(0)

# (name, fake predictions, expected % of boards found, what it tests)
checks = [
    ("perfect", {k: v for k, v in truth.items()}, 100,
     "the true corners themselves must score 100%"),
    ("reordered", {k: np.roll(v[::-1], 2, axis=0) for k, v in truth.items()}, 100,
     "the same corners listed in another order must still score 100%"),
    ("off by ~3 px", {k: v + rng.normal(0, 3, v.shape) for k, v in truth.items()}, None,
     "small errors: most boards found, not all"),
    ("shifted 20 px", {k: v + 20 for k, v in truth.items()}, 0,
     "every corner 28 px away (sqrt(20^2 + 20^2)) must score 0%"),
    ("no answer", {k: None for k in truth}, 0,
     "a detector that always gives up must score 0%"),
]

all_ok = True
for name, predictions, expected, meaning in checks:
    found = evaluate(predictions, truth)["found_pct"]
    ok = (80 < found < 100) if expected is None else abs(found - expected) < 1e-9
    all_ok &= ok
    print(f"{'OK  ' if ok else 'FAIL'} {name:14s} found {found:5.1f}%   ({meaning})")
print("\nScoring script works." if all_ok else "\nScoring script has a problem!")
