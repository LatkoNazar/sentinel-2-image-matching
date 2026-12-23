"""Create 512 px aligned windows with measured coverage and saturation."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window

BASE = Path(__file__).resolve().parents[1]
META = json.loads((BASE / "studies/manifest.json").read_text())


def extract(band):
    audit = []
    for season, key in META["dates"].items():
        key = key.replace("TCI.jp2", band + ".jp2")
        file = BASE / "data/raw" / Path(key).name
        file.parent.mkdir(exist_ok=True, parents=True)
        if not file.exists():
            archive = file.with_suffix(".zip")
            with (
                urlopen(
                    "https://www.kaggle.com/api/v1/datasets/download/isaienkov/deforestation-in-ukraine/"
                    + quote(key, safe=""),
                    timeout=240,
                ) as r,
                archive.open("wb") as f,
            ):
                shutil.copyfileobj(r, f)
            with (
                zipfile.ZipFile(archive) as z,
                z.open(file.name) as src,
                file.with_suffix(".partial").open("wb") as dest,
            ):
                shutil.copyfileobj(src, dest)
            file.with_suffix(".partial").replace(file)
        print(file, flush=True)
        with rasterio.open(file) as src:
            if src.crs.to_epsg() != 32636 or tuple(src.transform)[:6] != (
                10,
                0,
                699960,
                0,
                -10,
                5600040,
            ):
                raise ValueError("Grid mismatch")
            for name, (x, y) in META["regions"].items():
                im = src.read(window=Window(x, y, 512, 512))
                if im.shape[1:] != (512, 512):
                    raise ValueError("Truncated crop")
                img = im.transpose(1, 2, 0)[:, :, ::-1] if band == "TCI" else im[0]
                target = BASE / "seasonal" / f"{name}-{season}-{band}.png"
                if not cv2.imwrite(str(target), img):
                    raise OSError(target)
                audit.append(
                    {
                        "file": target.name,
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                        "empty": float(np.mean(np.all(im == 0, axis=0))),
                        "p02": float(np.percentile(img, 2)),
                        "p98": float(np.percentile(img, 98)),
                        "saturated": float((im == 255).mean())
                        if band == "TCI"
                        else None,
                    }
                )
    (BASE / "results" / f"quality-{band}.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )


if __name__ == "__main__":
    import sys

    for band in sys.argv[1:] or ["TCI", "B04"]:
        extract(band)
