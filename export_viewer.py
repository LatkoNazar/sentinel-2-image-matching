"""Export the same examples for all three checkpoints. No browser inference."""

import json
import shutil
from itertools import combinations

from compare import MODELS, model
from inference import ROOT, displacement, match, np, read, spread, tiled
from prepare import META


def predict(net):
    grid = []
    shift = []
    for i in range(1, 5):
        for a, b in combinations(META["dates"], 2):
            pts = match(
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
                    "within3": int((errors <= 3).sum()),
                    "points": spread(pts, 128).round(3).tolist(),
                }
            )
    for a, b in [("summer", "autumn"), ("autumn", "summer")]:
        pts = tiled(net, *[read(ROOT / f"samples/shift-{date}.png") for date in (a, b)])
        d = displacement(pts)
        shift.append(
            {
                "a": a,
                "b": b,
                "count": len(pts),
                "points": spread(pts).round(3).tolist(),
                "shift": d.round(2).tolist() if d is not None else None,
            }
        )
    return {"grid": grid, "shift": shift}


if __name__ == "__main__":
    chips = ROOT / "web/chips"
    chips.mkdir(exist_ok=True, parents=True)
    for src in [
        *(ROOT / "seasonal").glob("test*-TCI.png"),
        *(ROOT / "samples").glob("shift-*.png"),
    ]:
        shutil.copyfile(src, chips / src.name)
    data = {name: predict(model(name)) for name in MODELS}
    (ROOT / "web/predictions.js").write_text(
        "const predictions=" + json.dumps(data, separators=(",", ":")) + ";\n"
    )
