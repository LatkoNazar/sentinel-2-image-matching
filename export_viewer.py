"""Export the same examples for all three checkpoints. No browser inference."""

import csv
import json
import shutil
from datetime import datetime
from itertools import combinations

from compare import MODELS, model
from holdout import data as load_sites
from inference import ROOT, adaptive, cv, displacement, match, np, read, spread, tiled
from prepare import META


def run(net, a, b, tiles=False):
    if net.coarse_matching.thr < 0.05:
        return adaptive(net, a, b, tiles)
    return (tiled if tiles else match)(net, a, b), 0.5


def predict(net):
    grid = []
    shift = []
    for i in range(1, 5):
        for a, b in combinations(META["dates"], 2):
            pts, threshold = run(
                net,
                *[read(ROOT / f"seasonal/test{i}-{date}-TCI.png") for date in (a, b)],
            )
            errors = np.linalg.norm(pts[:, 2:4] - pts[:, :2], axis=1)
            grid.append(
                {
                    "region": i,
                    "a": a,
                    "b": b,
                    "count": len(pts),
                    "threshold": threshold,
                    "within3": int((errors <= 3).sum()),
                    "points": spread(pts, 128).round(3).tolist(),
                }
            )
    for a, b in [("summer", "autumn"), ("autumn", "summer")]:
        pts, threshold = run(
            net,
            *[read(ROOT / f"samples/shift-{date}.png") for date in (a, b)],
            tiles=True,
        )
        d = displacement(pts)
        shift.append(
            {
                "a": a,
                "b": b,
                "count": len(pts),
                "points": spread(pts).round(3).tolist(),
                "threshold": threshold,
                "shift": d.round(2).tolist() if d is not None else None,
            }
        )
    return {"grid": grid, "shift": shift}


def international(nets):
    result = {name: [] for name in nets}
    with (ROOT / "holdout.csv").open() as f:
        meta = {(r["site"], r["season"]): r for r in csv.DictReader(f)}
    for site, images in load_sites().items():
        dates = {}
        for season, image in images.items():
            info = meta[site, season]
            stamp = info["url"].split("/")[-2].split("_")[2]
            dates[season] = (
                datetime.strptime(stamp, "%Y%m%d").strftime("%d %b %Y").upper()
            )
            target = ROOT / f"web/chips/{site}-{season}.jpg"
            if not cv.imwrite(str(target), image, [cv.IMWRITE_JPEG_QUALITY, 90]):
                raise OSError(target)
        for a, b in combinations(META["dates"], 2):
            for key, net in nets.items():
                pts, cutoff = run(net, images[a], images[b])
                result[key].append(
                    {
                        "site": site,
                        "country": info["country"],
                        "dates": dates,
                        "a": a,
                        "b": b,
                        "threshold": cutoff,
                        "count": len(pts),
                        "points": spread(pts, 128).round(3).tolist(),
                    }
                )
    return result


if __name__ == "__main__":
    chips = ROOT / "web/chips"
    chips.mkdir(exist_ok=True, parents=True)
    for src in [
        *(ROOT / "seasonal").glob("test*-TCI.png"),
        *(ROOT / "samples").glob("shift-*.png"),
    ]:
        shutil.copyfile(src, chips / src.name)
    data = {name: predict(model(name)) for name in MODELS}
    tuned = model("augmented")
    tuned.coarse_matching.thr = 0.04999
    data["adaptive"] = predict(tuned)
    sites = international({"outdoor": model("outdoor"), "adaptive": tuned})
    (ROOT / "web/sites.js").write_text(
        "const sites=" + json.dumps(sites, separators=(",", ":")) + ";\n"
    )
    (ROOT / "web/predictions.js").write_text(
        "const predictions=" + json.dumps(data, separators=(",", ":")) + ";\n"
    )
