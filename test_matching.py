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
