"""Run the E08 matcher on an arbitrary pair of 512 x 512 colour chips."""

import argparse
import json
from pathlib import Path

from inference import cv, draw, read

from .deep import backend
from .refine import refine

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("target")
    p.add_argument("--out", type=Path, default=Path("output/refined"))
    args = p.parse_args()
    a, b = read(args.reference), read(args.target)
    if a.shape != b.shape or a.shape[:2] != (512, 512):
        p.error("Use two 512 × 512 windows from overlapping scenes.")
    matrix, pairs = refine(backend("loftr"), a, b)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "matches.json").write_text(
        json.dumps({"matrix": matrix.tolist(), "matches": pairs.tolist()})
    )
    if not cv.imwrite(str(args.out / "matches.jpg"), draw(a, b, pairs)):
        raise OSError(args.out)
    print(len(pairs), "inliers", matrix)
