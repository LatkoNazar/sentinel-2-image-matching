"""Estimate a reference-to-target similarity and export matched pixel coordinates."""

from pathlib import Path
import argparse, json
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/filter.json"
cv.setNumThreads(2)


def read(path):
    img = cv.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot decode {path}")
    return img


def detect(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    gray = cv.createCLAHE(2.0, (8, 8)).apply(gray)
    keys, desc = cv.SIFT_create(
        nfeatures=3500, contrastThreshold=0.02
    ).detectAndCompute(gray, None)
    if desc is None:
        return [], None
    return keys, np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-9))


def candidates(a, b):
    """RootSIFT nearest neighbours and local evidence, without any spatial prior."""
    ka, da = detect(a)
    kb, db = detect(b)
    if len(ka) < 2 or len(kb) < 2:
        return np.empty((0, 8))
    matcher = cv.BFMatcher()
    reverse = matcher.match(db, da)
    rows = []
    for m, n in matcher.knnMatch(da, db, k=2):
        left, right = ka[m.queryIdx], kb[m.trainIdx]
        rows.append(
            [
                *left.pt,
                *right.pt,
                m.distance / max(1e-8, n.distance),
                m.distance,
                abs(np.log(left.size / right.size)),
                float(reverse[m.trainIdx].trainIdx == m.queryIdx),
            ]
        )
    return np.asarray(rows)


def project(points, M):
    return points @ M[:, :2].T + M[:, 2]


def fit(rows, tolerance):
    if len(rows) < 6:
        raise ValueError("Insufficient correspondences")
    M, mask = cv.estimateAffinePartial2D(
        rows[:, :2].copy(),
        rows[:, 2:4].copy(),
        method=cv.RANSAC,
        ransacReprojThreshold=tolerance,
        maxIters=5000,
    )
    if M is None or mask.sum() < 6:
        raise ValueError("No consistent alignment")
    good = rows[
        np.linalg.norm(project(rows[:, :2], M) - rows[:, 2:4], axis=1) <= tolerance
    ]
    if len(good) < 6 or abs(np.linalg.det(M[:, :2])) < 1e-5:
        raise ValueError("Degenerate alignment")
    return M, good


def select(rows, weights):
    if weights is None:
        return rows[rows[:, 4] < 0.75]
    logits = rows[:, 4:] @ weights["coef"] + weights["bias"]
    return rows[logits > 0]


def register(a, b, learned=True):
    """Coarse search followed by overlapping target windows at original resolution."""
    weights = json.loads(MODEL.read_text()) if learned else None
    scale = min(1, 1024 / max(*a.shape[:2], *b.shape[:2]))

    def preview(im):
        return cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    coarse = select(candidates(preview(a), preview(b)), weights)
    rough, _ = fit(coarse, 4)
    rough[:, 2] /= scale
    tiles = []
    for y in range(0, len(a), 512):
        for x in range(0, a.shape[1], 512):
            tile = a[y : y + 512, x : x + 512]
            h, w = tile.shape[:2]
            corners = project(
                np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]]), rough
            )
            l, t = np.maximum(0, np.floor(corners.min(axis=0)).astype(int) - 64)
            r, d = np.minimum(
                b.shape[1::-1], np.ceil(corners.max(axis=0)).astype(int) + 64
            )
            if min(w, h, r - l, d - t) < 32:
                continue
            pts = select(candidates(tile, b[t:d, l:r]), weights)
            pts[:, :4] += [x, y, l, t]
            tiles.append(pts)
    if not tiles:
        raise ValueError("No overlap")
    M, good = fit(np.vstack(tiles), 3)
    return M, good[:, :4]


def draw(a, b, pairs):
    """Display the same matches on independent scaled previews."""
    scale = min(1, 800 / max(a.shape[1], b.shape[1]))
    h = max(len(a), len(b))
    canvas = np.zeros(
        (round(h * scale), round(a.shape[1] * scale) + round(b.shape[1] * scale), 3),
        np.uint8,
    )
    off = round(a.shape[1] * scale)
    for image, x in [(a, 0), (b, off)]:
        small = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        canvas[: len(small), x : x + small.shape[1]] = small
    for x, y, u, v in pairs[
        np.linspace(0, len(pairs) - 1, min(24, len(pairs)), dtype=int)
    ]:
        p, q = (
            (round(x * scale), round(y * scale)),
            (off + round(u * scale), round(v * scale)),
        )
        cv.line(canvas, p, q, (231, 200, 58), 1, cv.LINE_AA)
        for point in [p, q]:
            cv.circle(canvas, point, 5, (30, 148, 255), 2, cv.LINE_AA)
    return canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("target")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    a, b = read(args.reference), read(args.target)
    M, pairs = register(a, b, not args.baseline)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "matches.json").write_text(
        json.dumps(dict(matrix=M.tolist(), matches=pairs.tolist()))
    )
    if not cv.imwrite(str(args.output / "matches.jpg"), draw(a, b, pairs)):
        raise IOError(args.output)
    print(len(pairs), "inliers", M)
