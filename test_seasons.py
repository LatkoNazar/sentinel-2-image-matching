"""Verify data provenance, split integrity, transforms and reported denominators."""

import hashlib
import itertools
import json

from studies.benchmark import META, ROOT, load, np, preprocess, score
from studies.summary import METHODS, records


def test_split():
    windows = META["regions"]
    assert len(windows) == 9
    for (x, y), (u, v) in itertools.combinations(windows.values(), 2):
        assert abs(x - u) >= 512 or abs(y - v) >= 512
    for band in ["TCI", "B04"]:
        rows = json.loads((ROOT / f"results/quality-{band}.json").read_text())
        assert len(rows) == 36
        for r in rows:
            assert (
                hashlib.sha256((ROOT / "seasonal" / r["file"]).read_bytes()).hexdigest()
                == r["sha256"]
            )


def test_normalize():
    a = load("test1", "winter")
    red = load("test1", "winter", "B04")
    assert red.dtype == np.uint16 and red.max() > 255
    for mode in ["grad", "gray", "clahe", "red", "stretch"]:
        x = preprocess(red if mode == "red" else a, mode)
        assert x.dtype == np.uint8 and x.shape == (512, 512)
    assert not preprocess(np.zeros_like(red), "red").any()


def test_scores():
    M = np.eye(2, 3)
    p = np.array([[1, 1, 1, 1]], float)
    assert score(M, M, p)["ok"]
    assert not score(M + np.array([[0, 0, 4], [0, 0, 0]]), M, p)["ok"]
    for method in METHODS:
        for split, n in [("val", 12), ("test", 48)]:
            rows = records(method, split)
            assert len(rows) == n
            assert sum(x["b"] == "winter" for x in rows) == n // 2
            for r in rows:
                assert r["ok"] == (r.get("median_px", 999) <= 3)
                if "inliers" in r:
                    assert r["inliers"] >= 6 and 0 <= r["correct_at_3"] <= r["inliers"]
