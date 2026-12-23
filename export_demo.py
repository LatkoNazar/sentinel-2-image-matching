"""Export a fixed gallery of measured pairs for the static viewer."""

from inference import ROOT, read, register, cv, json
from itertools import combinations

gallery = []
for region in ["test", "south"]:
    for a, b in combinations(sorted((ROOT / "samples").glob(region + "-*.png")), 2):
        ref, target = read(a), read(b)
        for path, img in [(a, ref), (b, target)]:
            assert cv.imwrite(
                str(ROOT / "web" / f"{path.stem}.jpg"),
                img,
                [cv.IMWRITE_JPEG_QUALITY, 94],
            )
        matrix, pairs = register(ref, target)
        gallery.append(
            dict(
                a=a.stem,
                b=b.stem,
                pairs=pairs.round(3).tolist(),
                matrix=matrix.tolist(),
            )
        )
(ROOT / "web/gallery.js").write_text("const gallery = " + json.dumps(gallery) + ";\n")
