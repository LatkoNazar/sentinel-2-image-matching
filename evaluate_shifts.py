"""Benchmark genuine overlapping crops. Input pixels only. No shifts given to LoFTR."""

import csv
from itertools import combinations

import rasterio
from rasterio.windows import Window

from inference import ROOT, displacement, loftr, np, tiled
from prepare import META


def cases(extra=False):
    for x, y in [(6700, 3300)] if extra else [(6100, 5100), (7800, 7200)]:
        images = {}
        for season, name in META["dates"].items():
            with rasterio.open(ROOT / "data/raw" / name.split("/")[-1]) as src:
                images[season] = (
                    src.read(window=Window(x, y, 2048, 2048))
                    .transpose(1, 2, 0)[:, :, ::-1]
                    .copy()
                )
        for i, (s, t) in enumerate(combinations(images, 2)):
            sign = 1 if i % 2 == 0 else -1
            for dx, dy in (
                [(733 * sign, -117), (-1024, 0)]
                if extra
                else [
                    (768 * sign, 0),
                    (-768 * sign, 0),
                    (0, 640 * sign),
                    (533 * sign, -377),
                    (1024, 0),
                ]
            ):
                ax, ay = 512 + dx // 2, 512 + dy // 2
                bx, by = ax - dx, ay - dy
                yield (
                    x,
                    s,
                    t,
                    dx,
                    dy,
                    images[s][ay : ay + 1024, ax : ax + 1024],
                    images[t][by : by + 1024, bx : bx + 1024],
                )


if __name__ == "__main__":
    import sys

    extra = "--extra" in sys.argv
    net = loftr()
    with (ROOT / ("results/shifts-extra.csv" if extra else "results/shifts.csv")).open(
        "w"
    ) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "region_x",
                "a",
                "b",
                "dx",
                "dy",
                "matches",
                "est_x",
                "est_y",
                "shift_error_px",
                "points_within3",
            ]
        )
        for x, s, t, dx, dy, a, b in cases(extra):
            assert a.shape == b.shape == (1024, 1024, 3)
            pts = tiled(net, a, b)
            d = displacement(pts)
            pos = abs(dx) < 1024
            err = np.linalg.norm(d - [dx, dy]) if d is not None and pos else None
            good = (
                int(
                    (
                        np.linalg.norm(pts[:, 2:4] - pts[:, :2] - [dx, dy], axis=1) <= 3
                    ).sum()
                )
                if pos
                else None
            )
            writer.writerow(
                [
                    x,
                    s,
                    t,
                    dx,
                    dy,
                    len(pts),
                    *(d.round(3) if d is not None else ["", ""]),
                    round(err, 3) if err is not None else "",
                    good,
                ]
            )
            f.flush()
