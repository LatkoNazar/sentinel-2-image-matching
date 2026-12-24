"""Test a fixed rejection retry on 12 unseen Sentinel-2 sites."""

import csv
import hashlib
from itertools import combinations

import rasterio
from rasterio.windows import Window

from compare import model
from inference import ROOT, adaptive, cv, displacement, match, np, read, tiled


def data():
    images = {}
    folder = ROOT / "data/holdout"
    folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "holdout.csv").open() as f:
        for r in csv.DictReader(f):
            site, date = r["site"], r["season"]
            path = folder / f"{site}-{date}.png"
            if not path.exists():
                with (
                    rasterio.Env(
                        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                        CPL_VSIL_CURL_USE_HEAD="NO",
                    ),
                    rasterio.open(r["url"]) as src,
                ):
                    rgb = src.read(window=Window(int(r["x"]), int(r["y"]), 512, 512))
                    if not cv.imwrite(str(path), rgb.transpose(1, 2, 0)[:, :, ::-1]):
                        raise OSError(path)
            a = read(path)
            if hashlib.sha256(a.tobytes()).hexdigest() != r["bgr_sha256"]:
                raise ValueError(path)
            images.setdefault(site, {})[date] = a
    return images


def cases(images):
    sites = sorted(images)
    for j, site in enumerate(sites):
        other = sites[(j + 1) % len(sites)]
        for i, (s, t) in enumerate(
            combinations(["spring", "summer", "autumn", "winter"], 2)
        ):
            a, b = images[site][s], images[site][t]
            yield site, s, t, "grid", False, a, b, (0, 0)
            dx, dy = [(192, 0), (-192, 0), (0, 192), (0, -192), (144, -96), (-144, 96)][
                (i + j) % 6
            ]
            x, y = 96 + dx // 2, 96 + dy // 2
            yield (
                site,
                s,
                t,
                "shift",
                True,
                a[y : y + 320, x : x + 320],
                b[y - dy : y - dy + 320, x - dx : x - dx + 320],
                (dx, dy),
            )
            yield (
                site,
                s,
                t,
                "adjacent",
                (i + j) % 3 == 0,
                a[:256, :256],
                b[:256, 256:],
                None,
            )
            yield site, s, t, "distant", False, a, images[other][t], None


def evaluate():
    images = data()
    baseline = model("outdoor")
    tuned = model("augmented")
    tuned.coarse_matching.thr = 0.04999
    with (ROOT / "results/holdout.csv").open("w", buffering=1) as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "site",
                "a",
                "b",
                "case",
                "tiled",
                "model",
                "threshold",
                "matches",
                "shift_error_px",
                "within3",
                "mean_error_px",
            ]
        )
        for site, s, t, kind, tiles, a, b, ref in cases(images):
            for variant in ["outdoor", "adaptive"]:
                if variant == "outdoor":
                    pts = (tiled if tiles else match)(baseline, a, b)
                    threshold = 0.5
                else:
                    pts, threshold = adaptive(tuned, a, b, tiles)
                metrics = ["", "", ""]
                if ref is not None and len(pts):
                    e = np.linalg.norm(pts[:, 2:4] - pts[:, :2] - ref, axis=1)
                    metrics = [
                        round(np.linalg.norm(displacement(pts) - ref), 5),
                        int((e <= 3).sum()),
                        round(e.mean(), 5),
                    ]
                w.writerow(
                    [
                        site,
                        s,
                        t,
                        kind,
                        int(tiles),
                        variant,
                        threshold,
                        len(pts),
                        *metrics,
                    ]
                )


if __name__ == "__main__":
    evaluate()
