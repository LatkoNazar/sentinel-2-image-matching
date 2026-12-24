"""Collect measured LoFTR displacements for the two- and four-window animations."""

import json

import rasterio
from rasterio.windows import Window

from inference import ROOT, cv, displacement, loftr, np, read, spread, tiled
from prepare import META

NAMES = ("summer", "autumn", "autumn", "summer")
W, H = 1152, 672


def extract_tiles():
    for i, season in enumerate(NAMES):
        src = ROOT / "data/raw" / META["dates"][season].split("/")[-1]
        with rasterio.open(src) as raster:
            crop = raster.read(
                window=Window(7320 + i % 2 * 720, 5720 + i // 2 * 432, W, H)
            )
        if not cv.imwrite(
            str(ROOT / f"samples/mosaic-{i}.png"), crop.transpose(1, 2, 0)[:, :, ::-1]
        ):
            raise OSError("Cannot write tile")


def measure(net, a, b):
    p = tiled(net, a, b)
    if len(p) < 12:
        raise RuntimeError("Insufficient matches")
    return {
        "count": len(p),
        "delta": displacement(p).tolist(),
        "points": spread(p, 14).round(3).tolist(),
    }


def collect():
    net = loftr()
    tiles = [read(ROOT / f"samples/mosaic-{i}.png") for i in range(4)]
    result = {
        "pair": measure(
            net, *[read(ROOT / f"samples/shift-{s}.png") for s in NAMES[:2]]
        )
    }
    for i, j in [(0, 1), (2, 3), (0, 2), (1, 3)]:
        result[f"{i}{j}"] = measure(net, tiles[i], tiles[j])
    # The crop grid is axis aligned. Estimate one common stride per axis from opposite edges.
    result["step"] = [
        round(-np.mean([result[key]["delta"][axis] for key in keys]))
        for axis, keys in enumerate([("01", "23"), ("02", "13")])
    ]
    (ROOT / "results/mosaic.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["step"])


if __name__ == "__main__":
    import sys

    if "--extract" in sys.argv:
        extract_tiles()
    collect()
