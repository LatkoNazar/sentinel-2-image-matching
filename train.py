"""Learn to filter ambiguous descriptors on the training region only."""

from sklearn.linear_model import LogisticRegression
from inference import ROOT, MODEL, candidates, read
import json, numpy as np

if __name__ == "__main__":
    files = sorted((ROOT / "samples").glob("train-*.png"))
    ref = read(files[0])
    rows = np.vstack([candidates(ref, read(path)) for path in files[1:]])
    # Same-grid pixels are weak supervision, not surveyed landmarks.
    y = np.linalg.norm(rows[:, :2] - rows[:, 2:4], axis=1) <= 4
    clf = LogisticRegression(max_iter=500).fit(rows[:, 4:], y)
    MODEL.parent.mkdir(exist_ok=True)
    MODEL.write_text(
        json.dumps(
            dict(
                coef=clf.coef_[0].tolist(),
                bias=float(clf.intercept_[0]),
                positives=int(y.sum()),
                total=len(y),
            ),
            indent=2,
        )
        + "\n"
    )
    print(MODEL.read_text())
