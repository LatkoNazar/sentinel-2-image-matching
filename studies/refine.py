"""Reproject the second scene, match overlapping blocks, restore native coordinates."""

from .benchmark import cv, fit, np, project, run
from .deep import backend


def refine(matcher, a, b):
    coarse, initial = fit(matcher(a, b), 4)
    aligned = cv.warpAffine(
        b, coarse, (a.shape[1], a.shape[0]), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    blocks = []
    for y in [0, 224]:
        for x in [0, 224]:
            chip = np.s_[y : y + 288, x : x + 288]
            pts = matcher(a[chip], aligned[chip])
            pts += [x, y, x, y]
            pts[:, 2:] = project(pts[:, 2:], coarse)
            blocks.append(pts)
    points = np.vstack(blocks)
    # One contribution per 4 px cell avoids counting overlap twice.
    _, keep = np.unique(np.floor(points[:, :2] / 4), axis=0, return_index=True)
    try:
        return fit(points[keep], 3)
    except ValueError:
        return coarse, initial


if __name__ == "__main__":
    base = backend("loftr")
    for split in ["val", "test"]:
        run("refined", lambda a, b: refine(base, a, b), split=split)
