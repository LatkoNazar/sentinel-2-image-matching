"""Common transforms, scoring and timing for four-season correspondence tests."""

import argparse
import itertools
import json
import time

import cv2 as cv
import numpy as np

from inference import ROOT, fit, project, register

from .dataset import META


def load(region, season, band="TCI"):
    path = ROOT / "seasonal" / f"{region}-{season}-{band}.png"
    x = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if x is None:
        raise FileNotFoundError(path)
    return x


def preprocess(x, mode):
    if x.ndim == 3:
        x = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    if mode == "gray":
        return x
    if mode == "grad":
        y = cv.GaussianBlur(x, (5, 5), 1.0)
        return cv.convertScaleAbs(
            cv.magnitude(cv.Sobel(y, cv.CV_32F, 1, 0), cv.Sobel(y, cv.CV_32F, 0, 1))
        )
    if mode in ("stretch", "red"):
        valid = x[x > 0]
        if not valid.size:
            return np.zeros(x.shape, np.uint8)
        lo, hi = np.percentile(valid, [2, 98])
        return np.clip(
            (x.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255
        ).astype(np.uint8)
    if mode == "clahe":
        return cv.createCLAHE(2.0, (8, 8)).apply(x)
    raise ValueError(mode)


def sift(a, b, mode="gray", root=True):
    detector = cv.SIFT_create(nfeatures=2000, contrastThreshold=0.02)

    def describe(im):
        img = preprocess(im, mode)
        k, d = detector.detectAndCompute(img, None)
        if d is None or len(k) < 2:
            raise ValueError("Too few features")
        if root:
            d = np.sqrt(d / (d.sum(axis=1, keepdims=True) + 1e-9))
        return k, d

    p, x = describe(a)
    q, y = describe(b)
    return np.asarray(
        [
            [*p[m.queryIdx].pt, *q[m.trainIdx].pt]
            for m, n in cv.BFMatcher().knnMatch(x, y, k=2)
            if m.distance < 0.75 * n.distance
        ]
    ).reshape(-1, 4)


def cases(region):
    for left, right in itertools.combinations(META["dates"], 2):
        for turn in (0, 7):
            truth = cv.getRotationMatrix2D((256, 256), turn, 1.03 if turn else 1.0)
            if turn:
                truth[:, 2] += [19, -12]
            yield left, right, turn, truth


def score(matrix, truth, pairs):
    grid = np.array(list(itertools.product([64, 256, 448], repeat=2)))
    error = float(
        np.median(np.linalg.norm(project(grid, matrix) - project(grid, truth), axis=1))
    )
    distance = np.linalg.norm(project(pairs[:, :2], truth) - pairs[:, 2:], axis=1)
    return {
        "ok": error <= 3,
        "median_px": round(error, 4),
        "inliers": len(pairs),
        "correct_at_3": int((distance <= 3).sum()),
    }


def run(name, matcher, band="TCI", split="test"):
    rows = []
    for region in META["regions"]:
        if not region.startswith(split):
            continue
        for left, right, turn, truth in cases(region):
            a, b = load(region, left, band), load(region, right, band)
            if turn:
                b = cv.warpAffine(b, truth, (512, 512))
            row = {
                "region": region,
                "a": left,
                "b": right,
                "rotation": turn,
                "ok": False,
            }
            start = time.perf_counter()
            try:
                matches = matcher(a, b)
                M, pts = matches if isinstance(matches, tuple) else fit(matches, 3)
                row.update(score(M, truth, pts))
            except ValueError as exc:
                if str(exc) not in [
                    "No consistent alignment",
                    "Insufficient correspondences",
                    "Too few features",
                    "Degenerate alignment",
                    "No overlap",
                ]:
                    raise
                row["failure"] = str(exc)
            row["ms"] = round(1000 * (time.perf_counter() - start), 2)
            rows.append(row)
    out = ROOT / "results/seasons"
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{name}-{split}.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(name, split, sum(x["ok"] for x in rows), len(rows), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "methods",
        nargs="*",
        default=["sift", "gray", "clahe", "grad", "stretch", "red", "filter"],
    )
    for mode in parser.parse_args().methods:
        for split in ["val", "test"]:
            run(
                mode,
                register
                if mode == "filter"
                else lambda a, b, mode=mode: sift(
                    a, b, "gray" if mode == "sift" else mode, mode != "sift"
                ),
                "B04" if mode == "red" else "TCI",
                split,
            )
