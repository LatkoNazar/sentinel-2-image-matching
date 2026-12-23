"""Run native-resolution matching on two downloaded Sentinel-2 products."""

from inference import ROOT, register, cv, np, json
import rasterio
from time import perf_counter


def scene(date):
    with rasterio.open(next((ROOT / "data/raw").glob(f"*_{date}*jp2"))) as src:
        return cv.cvtColor(src.read([1, 2, 3]).transpose(1, 2, 0), cv.COLOR_RGB2BGR)


if __name__ == "__main__":
    a, b = scene("20160830"), scene("20161026")
    start = perf_counter()
    M, pairs = register(a, b)
    result = dict(
        reference="20160830",
        target="20161026",
        shape=a.shape[:2],
        seconds_excluding_decode=perf_counter() - start,
        matrix=M.tolist(),
        inliers=len(pairs),
        median_pixel_displacement=float(
            np.median(np.linalg.norm(pairs[:, :2] - pairs[:, 2:], axis=1))
        ),
    )
    print(result)
    (ROOT / "results/full.json").write_text(json.dumps(result, indent=2) + "\n")
