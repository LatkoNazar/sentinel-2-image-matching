"""Benchmark genuine overlapping crops. Input pixels only. No shifts given to LoFTR."""

import csv
from itertools import combinations

import rasterio
from rasterio.windows import Window

from inference import ROOT, displacement, loftr, match, np, read, tiled
from prepare import META

MODELS = ("outdoor", "seasonal", "augmented")
FOLDER = ROOT / "output/adaptation"


def model(name):
    return loftr(None if name == "outdoor" else FOLDER / f"{name}.pt")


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


def suite():
    for region in range(1, 5):
        for s, t in combinations(META["dates"], 2):
            a, b = [
                read(ROOT / f"seasonal/test{region}-{date}-TCI.png") for date in (s, t)
            ]
            yield "grid", region, s, t, 0, 0, a, b
    for extra in [True, False]:
        for case in cases(extra):
            yield ("extra" if extra else "shift"), *case


def metrics(pts, dx, dy):
    d = displacement(pts)
    if d is None or abs(dx) >= 1024:
        return [len(pts), 0, "", "", "", ""]
    errors = np.linalg.norm(pts[:, 2:4] - pts[:, :2] - [dx, dy], axis=1)
    return [
        len(pts),
        int((errors <= 3).sum()),
        *d.round(5),
        round(np.linalg.norm(d - [dx, dy]), 5),
        round(errors.mean(), 5),
    ]


def benchmark(name):
    FOLDER.mkdir(exist_ok=True, parents=True)
    net = model(name)
    with (FOLDER / f"{name}.csv").open("w", buffering=1) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "suite",
                "region",
                "a",
                "b",
                "dx",
                "dy",
                "matches",
                "within3",
                "est_x",
                "est_y",
                "shift_error_px",
                "mean_point_error_px",
            ]
        )
        for group, x, s, t, dx, dy, a, b in suite():
            pts = (match if group == "grid" else tiled)(net, a, b)
            writer.writerow([name, group, x, s, t, dx, dy, *metrics(pts, dx, dy)])
    print(name, "complete", flush=True)


def publish():
    tables = [(FOLDER / f"{name}.csv").read_text().splitlines() for name in MODELS]
    if any(len(t) != 97 for t in tables):
        raise ValueError("Expected 96 cases per model")
    result = ROOT / "results/comparison.csv"
    result.write_text(
        "\n".join([tables[0][0]] + [line for t in tables for line in t[1:]]) + "\n"
    )
    (ROOT / "results/training.csv").write_bytes((FOLDER / "training.csv").read_bytes())
    with result.open() as f:
        rows = list(csv.DictReader(f))
    per_model = [[r for r in rows if r["model"] == name] for name in MODELS]
    shared = []
    for case in zip(*per_model, strict=True):
        if (
            len(
                {
                    tuple(r[k] for k in ("suite", "region", "a", "b", "dx", "dy"))
                    for r in case
                }
            )
            != 1
        ):
            raise ValueError("Mismatched evaluation cases")
        if all(r["mean_point_error_px"] for r in case):
            shared.append([float(r["mean_point_error_px"]) for r in case])
    if shared:
        print(
            "Equal-weight mean point error on",
            len(shared),
            "common pairs",
            dict(zip(MODELS, np.mean(shared, axis=0), strict=True)),
        )
    for name in MODELS:
        for group in ["grid", "shift", "extra", "all"]:
            subset = [
                r
                for r in rows
                if (group == "all" or r["suite"] == group) and r["model"] == name
            ]
            pos = [r for r in subset if abs(int(r["dx"])) < 1024]
            neg = [r for r in subset if abs(int(r["dx"])) >= 1024]
            accepted = [r for r in pos if int(r["matches"])]
            good = sum(float(r["shift_error_px"]) <= 3 for r in accepted)
            total = sum(int(r["matches"]) for r in pos)
            correct = sum(int(r["within3"]) for r in pos)
            fp = sum(int(r["matches"]) > 0 for r in neg)
            error = sum(
                float(r["mean_point_error_px"]) * int(r["matches"]) for r in accepted
            )
            print(
                name,
                group,
                f"success {good}/{len(pos)}, returned {len(accepted)}, false {fp}/{len(neg)}, points {correct}/{total}",
                f"{correct / total:.2%} mean {error / total:.3f}px"
                if total
                else "no points",
            )


if __name__ == "__main__":
    for name in MODELS:
        benchmark(name)
    publish()
