"""Native pairs only. The common Sentinel map grid supplies a reference, never a match input."""

import csv
from itertools import combinations

from inference import ROOT, cv, draw, json, loftr, match, np, read, spread


def evaluate():
    rows = []
    net = loftr()
    gallery = []
    import shutil

    (ROOT / "web/chips").mkdir(exist_ok=True)
    for src in (ROOT / "seasonal").glob("test*-TCI.png"):
        shutil.copyfile(src, ROOT / "web/chips" / src.name)
    for i in range(1, 5):
        images = {
            s: read(ROOT / f"seasonal/test{i}-{s}-TCI.png")
            for s in ["spring", "summer", "autumn", "winter"]
        }
        for s, t in combinations(images, 2):
            a, b = images[s], images[t]
            pairs = match(net, a, b)
            e = np.linalg.norm(pairs[:, 2:4] - pairs[:, :2], axis=1)
            row = {
                "region": i,
                "a": s,
                "b": t,
                "count": len(e),
                "within3": int((e <= 3).sum()),
                "median": round(float(np.median(e)), 3) if len(e) else None,
            }
            rows.append(row)
            gallery.append(dict(**row, points=spread(pairs, 128).round(3).tolist()))
            if s == "summer" and t == "autumn":
                cv.imwrite(str(ROOT / f"results/test{i}.jpg"), draw(a, b, pairs))
    with (ROOT / "results/pairs.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "web/pairs.js").write_text("const pairs=" + json.dumps(gallery) + ";")


if __name__ == "__main__":
    evaluate()
