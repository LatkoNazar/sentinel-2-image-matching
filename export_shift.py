"""Publish both directions of the 25% example to the offline viewer."""

import json
import shutil

from inference import ROOT, displacement, loftr, read, spread, tiled

if __name__ == "__main__":
    net = loftr()
    rows = []
    for s in ("summer", "autumn"):
        shutil.copyfile(
            ROOT / f"samples/shift-{s}.png", ROOT / f"web/chips/shift-{s}.png"
        )
    for s, t in [("summer", "autumn"), ("autumn", "summer")]:
        a, b = [read(ROOT / f"samples/shift-{name}.png") for name in (s, t)]
        pts = tiled(net, a, b)
        d = displacement(pts)
        rows.append(
            {
                "a": s,
                "b": t,
                "count": len(pts),
                "points": spread(pts).round(3).tolist(),
                "shift": d.round(2).tolist() if d is not None else None,
            }
        )
    (ROOT / "web/shift.js").write_text("const shifted=" + json.dumps(rows) + ";")
