"""Reproduce native resolution samples from the original Kaggle archives."""

import hashlib, json, zipfile, shutil
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import rasterio
from rasterio.windows import Window
import cv2

ROOT = Path(__file__).resolve().parent


def prepare():
    raw = ROOT / "data/raw"
    raw.mkdir(exist_ok=True, parents=True)
    (ROOT / "samples").mkdir(exist_ok=True)
    manifest = json.loads((ROOT / "scenes.json").read_text())
    for scene in manifest["sources"]:
        key = scene["key"]
        path = raw / Path(key).name
        if not path.exists():
            url = (
                "https://www.kaggle.com/api/v1/datasets/download/isaienkov/deforestation-in-ukraine/"
                + quote(key, safe="")
            )
            archive = path.with_suffix(".zip")
            with urlopen(url, timeout=120) as response, archive.open("wb") as f:
                shutil.copyfileobj(response, f)
            with zipfile.ZipFile(archive) as z:
                (member,) = [n for n in z.namelist() if Path(n).name == path.name]
                with z.open(member) as src, path.open("wb") as f:
                    shutil.copyfileobj(src, f)
        if hashlib.sha256(path.read_bytes()).hexdigest() != scene["sha256"]:
            raise ValueError(f"Unexpected checksum: {path}")
        with rasterio.open(path) as src:
            for split, (x, y) in manifest["windows"].items():
                img = src.read([1, 2, 3], window=Window(x, y, 1024, 1024)).transpose(
                    1, 2, 0
                )
                dest = ROOT / "samples" / f"{split}-{scene['date']}.png"
                if not cv2.imwrite(str(dest), img[:, :, ::-1]):
                    raise IOError(dest)
                print(dest.name, flush=True)


if __name__ == "__main__":
    prepare()
