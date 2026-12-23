"""Build the published score table directly from run files."""

import json
import statistics

from .benchmark import META, ROOT, cases

METHODS = {
    "sift": ("E01", "SIFT · gray"),
    "gray": ("E01", "RootSIFT · gray"),
    "clahe": ("E01", "RootSIFT · CLAHE"),
    "grad": ("E01", "RootSIFT · gradients"),
    "stretch": ("E01", "RootSIFT · gray p2–98"),
    "red": ("E01", "RootSIFT · B04 p2–98"),
    "filter": ("E02", "RootSIFT · logistic"),
    "lightglue": ("E03", "SuperPoint + LightGlue"),
    "loftr": ("E04", "LoFTR · gray"),
    "loftr-clahe": ("E04", "LoFTR · CLAHE"),
    "loftr-red": ("E04", "LoFTR · B04 p2–98"),
    "roma-rgb": ("E05", "RoMa · RGB"),
    "roma-gray": ("E05", "RoMa · gray"),
    "adapted": ("E06", "LoFTR · tuned projection"),
    "adapted-low": ("E06", "LoFTR · low LR"),
    "plain": ("E07", "Siamese · paired"),
    "augmented": ("E07", "Siamese · augmented"),
    "refined": ("E08", "LoFTR · coarse to fine"),
}


def records(method, split):
    rows = json.loads((ROOT / "results/seasons" / f"{method}-{split}.json").read_text())
    expected = [
        (region, a, b, t)
        for region in META["regions"]
        if region.startswith(split)
        for a, b, t, _ in cases(region)
    ]
    assert [(r["region"], r["a"], r["b"], r["rotation"]) for r in rows] == expected
    return rows


def stats(rows):
    fits = [x for x in rows if "median_px" in x]
    return {
        "n": len(rows),
        "passed": sum(x["ok"] for x in rows),
        "fits": len(fits),
        "winter": sum(x["ok"] for x in rows if x["b"] == "winter"),
        "rotated": sum(x["ok"] for x in rows if x["rotation"]),
        "median": round(statistics.median(x["median_px"] for x in fits), 2)
        if fits
        else None,
        "ms": round(statistics.median(x["ms"] for x in rows), 1),
        "inlier_precision": round(
            sum(x["correct_at_3"] for x in fits)
            / max(1, sum(x["inliers"] for x in fits)),
            3,
        ),
    }


if __name__ == "__main__":
    table = [
        "# Four-season benchmark",
        "",
        "Each method uses the same 48 test cases. Success requires a returned fit and a median grid error of at most three pixels. Errors summarize returned fits only. Time includes matching and fitting, excluding model loading and file I/O. Timings are indicative and depend on hardware and concurrent jobs.",
        "",
        "| Study | Method | Val /12 | Test /48 | Winter /24 | Rotated /24 | Fits | Median px | Median ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out = []
    for key, (code, name) in METHODS.items():
        rows = records(key, "test")
        val = stats(records(key, "val"))["passed"]
        s = stats(rows)
        print(key, val, s["passed"], s["winter"], s["median"])
        table.append(
            f"| {code} | [{name}](../results/seasons/{key}-test.json) | {val} | {s['passed']} | {s['winter']} | {s['rotated']} | {s['fits']} | {s['median']} | {s['ms']} |"
        )
        out.append(
            [
                code,
                name,
                val,
                [
                    [
                        r["region"],
                        r["a"],
                        r["b"],
                        r["rotation"],
                        r.get("median_px"),
                        r["ok"],
                    ]
                    for r in rows
                ],
            ]
        )
    (ROOT / "docs/benchmark.md").write_text("\n".join(table) + "\n")
    (ROOT / "web/stats.js").write_text("const runs = " + json.dumps(out) + ";\n")
