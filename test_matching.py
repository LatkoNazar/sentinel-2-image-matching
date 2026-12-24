import numpy as np

import inference as m


def test_motion_and_outlier():
    p = np.array([[i, 0, i - 71, 3, 0.9] for i in range(8)] + [[120, 22, 7, 10, 0.99]])
    assert np.array_equal(m.consensus(p), p[:8])
    assert m.consensus(p[:5]).shape == (0, 5)


def test_tiles(monkeypatch):
    monkeypatch.setattr(m, "locate", lambda *args: np.zeros(2))
    monkeypatch.setattr(
        m, "match", lambda *args: np.tile([1.0, 2.0, 3.0, 4.0, 0.8], (6, 1))
    )
    a = np.zeros((64, 64, 3))
    pairs = m.tiled(None, a, a, 32)
    assert np.allclose(pairs[-1], [33, 34, 35, 36, 0.8])


def test_spread():
    p = np.array([[i, i, i, i, 0.9] for i in range(50)])
    assert len(np.unique(m.spread(p, 10), axis=0)) == 10
    assert m.draw(
        np.zeros((50, 50, 3), np.uint8), np.zeros((50, 50, 3), np.uint8), p
    ).shape == (50, 100, 3)


def test_opposite_sides(monkeypatch):
    # A and B store the same world columns at different local coordinates.
    world = np.arange(224)[None, :, None].repeat(128, 0)
    a, b = world[:, 96:], world[:, :128]

    def fake(net, left, right, **kw):
        dx = int(left[0, 0, 0]) - int(right[0, 0, 0])
        if abs(dx) >= left.shape[1] or left.shape[1] == 128:
            return np.empty((0, 5))
        return np.array(
            [[max(0, -dx) + i, 4, max(0, dx) + i, 4, 0.9] for i in range(6)]
        )

    monkeypatch.setattr(m, "match", fake)
    for first, second, dx in [(a, b, 96), (b, a, -96)]:
        pairs = m.tiled(None, first, second, 64)
        assert len(pairs) == 12
        assert np.allclose(m.displacement(pairs), [dx, 0])
        assert np.all(pairs[:, [0, 2]] < 128)
        assert np.all(pairs[:, [0, 2]] >= 0)


def test_shared_pixels():
    world = np.arange(220 * 220).reshape(220, 220)
    for dx, dy in [(73, -31), (-31, 73), (0, -40), (-45, -39)]:
        ax, ay = max(dx, 0), max(dy, 0)
        bx, by = ax - dx, ay - dy
        a = world[ay : ay + 120, ax : ax + 120]
        b = world[by : by + 120, bx : bx + 120]
        left, right, origins = m.overlap(a, b, dx, dy)
        assert np.array_equal(left, right)
        assert np.array_equal(origins[2:] - origins[:2], [dx, dy])


def test_no_points(monkeypatch):
    monkeypatch.setattr(m, "match", lambda *args, **kw: np.empty((0, 5)))
    im = np.zeros((128, 128, 3))
    pts = m.tiled(None, im, im)
    assert pts.shape == (0, 5)
    assert m.displacement(pts) is None


def test_coarse_labels():
    from train import SIZE, indices

    side = SIZE // 8
    for dx, dy in [(0, 0), (12, -8), (-12, 12)]:
        i, j = indices(dx, dy)
        assert len(i) == (side - abs(dx)) * (side - abs(dy))
        assert np.all(j % side - i % side == dx)
        assert np.all(j // side - i // side == dy)


def test_split_separation():
    from train import META, TRAIN, VAL

    def separate(a, b):
        x, y, w, h = a
        u, v, r, s = b
        return x + w <= u or u + r <= x or y + h <= v or v + s <= y

    assert separate(TRAIN, VAL)
    windows = [(*origin, 512, 512) for origin in META["regions"].values()]
    windows.extend(
        [(6700, 3300, 2048, 2048), (6100, 5100, 2048, 2048), (7800, 7200, 2048, 2048)]
    )
    for region in (TRAIN, VAL):
        assert all(separate(region, w) for w in windows)


def test_point_and_shift_errors():
    from compare import metrics

    pts = np.array([[0, 0, 5, 4, 1], [1, 0, 9, 8, 1]])
    assert metrics(pts, 5, 4) == [2, 1, 6.5, 6, 2.5, 2.5]
    assert metrics(pts, 1024, 0) == [2, 0, "", "", "", ""]
    assert metrics(np.empty((0, 5)), 0, 0) == [0, 0, "", "", "", ""]


def test_augmentation_preserves_supervision():
    import random

    from train import sample

    images = list(
        np.random.default_rng(2).integers(1, 255, (4, 512, 512), dtype=np.uint8)
    )
    a, i, j = sample(images, random.Random(42))
    b, u, v = sample(images, random.Random(42), random.Random(137))
    assert m.torch.equal(i, u) and m.torch.equal(j, v)
    assert not m.torch.equal(a, b)
    assert b.min() >= 0 and b.max() <= 1


def test_viewer_and_benchmark_agree():
    import csv
    import json

    from compare import MODELS

    script = (m.ROOT / "web/predictions.js").read_text()
    viewer = json.loads(
        script.removeprefix("const predictions=").strip().removesuffix(";")
    )
    with (m.ROOT / "results/comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    for name in MODELS:
        subset = [r for r in rows if r["model"] == name]
        assert len(subset) == 96
        assert sum(abs(int(r["dx"])) == 1024 for r in subset) == 18
        grid = [r for r in subset if r["suite"] == "grid"]
        assert len(grid) == 24
        for row, example in zip(grid, viewer[name]["grid"], strict=True):
            assert (int(row["region"]), row["a"], row["b"]) == (
                example["region"],
                example["a"],
                example["b"],
            )
            assert int(row["matches"]) == example["count"]
            assert int(row["within3"]) == example["within3"]


def test_retry_on_rejection_only(monkeypatch):
    from types import SimpleNamespace

    net = SimpleNamespace(coarse_matching=SimpleNamespace(thr=0.04999))
    image = np.ones((64, 64, 3), dtype=np.uint8)
    calls = []

    def low_confidence(net, a, b):
        calls.append(1)
        return np.array([[x, 0, x + 4, 0, 0.1] for x in range(8)])

    monkeypatch.setattr(m, "candidates", low_confidence)
    pts, t = m.adaptive(net, image, image)
    assert len(pts) == 8 and t == 0.05 and len(calls) == 1
    monkeypatch.setattr(
        m,
        "candidates",
        lambda *args: np.array(
            [[x, 0, x + 4, 0, 0.8 if x < 7 else 0.1] for x in range(8)]
        ),
    )
    pts, t = m.adaptive(net, image, image)
    assert len(pts) == 7 and t == 0.5


def test_holdout_integrity():
    import csv
    import json
    from collections import Counter

    with (m.ROOT / "results/holdout.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (m.ROOT / "holdout.csv").open() as f:
        scenes = list(csv.DictReader(f))
    assert len(scenes) == 48 and len({r["country"] for r in scenes}) == 12
    script = (m.ROOT / "web/sites.js").read_text()
    sites = json.loads(script.removeprefix("const sites=").strip().removesuffix(";"))
    for name in ["outdoor", "adaptive"]:
        cases = [r for r in rows if r["model"] == name]
        assert Counter(r["case"] for r in cases) == dict.fromkeys(
            ["grid", "shift", "adjacent", "distant"], 72
        )
        assert len({(r["site"], r["a"], r["b"], r["case"]) for r in cases}) == 288
        for r, v in zip(
            [r for r in cases if r["case"] == "grid"], sites[name], strict=True
        ):
            assert (r["site"], r["a"], r["b"]) == (v["site"], v["a"], v["b"])
            assert int(r["matches"]) == v["count"]
            assert float(r["threshold"]) == v["threshold"]
