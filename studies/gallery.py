"""Produce small previews from the same preprocessing functions as the benchmark."""

from .benchmark import META, ROOT, cv, load, preprocess

out = ROOT / "web/chips"
out.mkdir(exist_ok=True)
for region in META["regions"]:
    if not region.startswith("test"):
        continue
    for season in META["dates"]:
        for mode in ["rgb", "gray", "clahe", "grad", "red", "stretch"]:
            img = load(region, season, "B04" if mode == "red" else "TCI")
            if mode != "rgb":
                img = preprocess(img, mode)
            small = cv.resize(img, (336, 336), interpolation=cv.INTER_AREA)
            if not cv.imwrite(
                str(out / f"{region}-{season}-{mode}.webp"),
                small,
                [cv.IMWRITE_WEBP_QUALITY, 90],
            ):
                raise OSError(out)
