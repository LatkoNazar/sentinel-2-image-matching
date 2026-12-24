"""Match two north-up, same-resolution Sentinel-2 views. Coordinates are (x,y)."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from urllib.request import urlretrieve

import cv2 as cv
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)


def loftr(adapter=None):
    from kornia.feature import LoFTR

    file = ROOT / "data/weights/outdoor.ckpt"
    file.parent.mkdir(exist_ok=True, parents=True)
    if not file.exists():
        urlretrieve(
            "https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt", file
        )
    if (
        hashlib.sha256(file.read_bytes()).hexdigest()
        != "21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec"
    ):
        raise ValueError("LoFTR checksum")
    model = LoFTR(pretrained=None)
    model.load_state_dict(
        torch.load(file, map_location="cpu", weights_only=True)["state_dict"]
    )
    if adapter is not None:
        weights = torch.load(adapter, map_location="cpu", weights_only=True)
        model.loftr_coarse.layers[-2:].load_state_dict(weights, strict=True)
    return model.eval().to(DEVICE)


def tensor(img):
    return torch.from_numpy(img).to(DEVICE, dtype=torch.float32)[None, None] / 255.0


def read(path):
    im = cv.imread(str(path))
    if im is None:
        raise ValueError(f"Cannot read {path}")
    return im


def consensus(matches, radius=6):
    """Keep original observations supporting the median shift. No coordinate warping."""
    if len(matches) < 6:
        return np.empty((0, 5))
    delta = matches[:, 2:4] - matches[:, :2]
    keep = np.linalg.norm(delta - np.median(delta, axis=0), axis=1) <= radius
    if keep.sum() < max(6, len(matches) * 0.25):
        return np.empty((0, 5))
    return matches[keep]


@torch.inference_mode()
def candidates(net, a, b):
    if a.shape != b.shape:
        raise ValueError("Use equal-sized windows at the same ground resolution")
    h, w = a.shape[:2]
    if min(h, w) < 32:
        raise ValueError("Window too small")

    def prep(im):
        return tensor(
            cv.resize(
                cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                (384, 384),
                interpolation=cv.INTER_AREA,
            )
        )

    out = net({"image0": prep(a), "image1": prep(b)})
    xy = torch.cat([out["keypoints0"], out["keypoints1"]], 1).cpu().numpy()
    xy = (xy + 0.5) * np.array([w, h, w, h]) / 384 - 0.5
    score = out["confidence"].cpu().numpy()
    return np.column_stack([xy, score])


class Retry:
    """One image pair. Reuse identical LoFTR windows across confidence cutoffs."""

    def __init__(self, net):
        self.net = net
        self.cache = {}
        self.threshold = 0.5

    def points(self, a, b):
        key = (a.shape, hashlib.sha256(a.tobytes() + b.tobytes()).digest())
        if key not in self.cache:
            self.cache[key] = candidates(self.net, a, b)
        return self.cache[key]


def match(net, a, b, radius=6):
    if isinstance(net, Retry):
        pts, threshold = net.points(a, b), net.threshold
    else:
        pts, threshold = candidates(net, a, b), 0.5
    return consensus(pts[pts[:, 4] >= threshold], radius)


def adaptive(net, a, b, use_tiles=False):
    """Use a dedicated net with coarse_matching.thr set below 0.05."""
    if net.coarse_matching.thr >= 0.05:
        raise ValueError("Set the internal LoFTR threshold below 0.05")
    run = tiled if use_tiles else match
    pair = Retry(net)
    pts = run(pair, a, b)
    if not len(pts):
        pair.threshold = 0.05
        pts = run(pair, a, b)
    return pts, pair.threshold


def displacement(pairs):
    """Vector from a point in A to its corresponding coordinates in B."""
    if not len(pairs):
        return None
    return np.median(pairs[:, 2:4] - pairs[:, :2], axis=0)


def overlap(a, b, dx, dy):
    """Two equal windows in original pixels, with independent (x,y) origins."""
    ax, ay = max(0, -dx), max(0, -dy)
    bx, by = max(0, dx), max(0, dy)
    h, w = a.shape[:2]
    h -= abs(dy)
    w -= abs(dx)
    return (
        a[ay : ay + h, ax : ax + w],
        b[by : by + h, bx : bx + w],
        np.array([ax, ay, bx, by]),
    )


def locate(net, a, b):
    """Try the full scene first, then opposite sides for narrow intersections."""
    h, w = a.shape[:2]

    # Six pixels in the preview can span many more pixels in a full scene.
    def preview(left, right):
        return match(net, left, right, radius=max(6, max(left.shape[:2]) * 3 / 384))

    shift = displacement(preview(a, b))
    if shift is not None:
        return shift
    # Zoom into opposite edges when a thin overlap was lost in the overview.
    for frac in (0.5, 2 / 3):
        best = None
        support = 0
        sx, sy = round(w * frac), round(h * frac)
        offsets = [(sx, 0), (-sx, 0), (0, sy), (0, -sy)]
        if frac == 0.5:
            offsets.extend((x, y) for x in (sx, -sx) for y in (sy, -sy))
        for dx, dy in offsets:
            left, right, origins = overlap(a, b, dx, dy)
            if min(left.shape[:2]) < 32:
                continue
            pts = preview(left, right)
            if len(pts) > support:
                support = len(pts)
                best = displacement(pts) + origins[2:] - origins[:2]
        if best is not None:
            return best
    return None


def tiled(net, a, b, size=512):
    """Locate the shared region, match it in tiles, then restore both coordinate systems."""
    if a.shape != b.shape or min(a.shape[:2]) < 32 or size < 32:
        raise ValueError("Use equal-sized images and tiles of at least 32 px")
    shift = locate(net, a, b)
    # A failed overview can still hide small aligned features at full resolution.
    dx, dy = (0, 0) if shift is None else np.rint(shift).astype(int)
    left, right, origins = overlap(a, b, dx, dy)
    h, w = left.shape[:2]
    if min(h, w) < 32:
        return np.empty((0, 5))

    def boundaries(n):
        return np.linspace(0, n, min(n // 32, (n + size - 1) // size) + 1, dtype=int)

    rows = []
    xs, ys = boundaries(w), boundaries(h)
    for y, y1 in itertools.pairwise(ys):
        for x, x1 in itertools.pairwise(xs):
            pts = match(net, left[y:y1, x:x1], right[y:y1, x:x1])
            pts[:, :4] += origins + [x, y, x, y]
            rows.append(pts)
    # Multiple search windows increase the chance of a small accidental cluster.
    result = consensus(np.vstack(rows))
    return result if len(result) >= 12 else np.empty((0, 5))


def spread(pairs, n=22):
    """Spatially diverse subset for the figure only."""
    if len(pairs) <= n:
        return pairs
    pts = pairs[:, :2]
    ids = [pairs[:, 4].argmax()]
    nearest = np.full(len(pts), np.inf)
    while len(ids) < n:
        nearest = np.minimum(nearest, np.linalg.norm(pts - pts[ids[-1]], axis=1))
        nearest[ids] = -1
        ids.append((nearest * pairs[:, 4]).argmax())
    return pairs[ids]


def draw(a, b, pairs):
    canvas = np.hstack([a, b])
    s = max(1, round(a.shape[1] / 512))
    for x, y, u, v, _ in spread(pairs):
        l, r = (round(x), round(y)), (round(u) + a.shape[1], round(v))
        cv.line(canvas, l, r, (228, 196, 61), s, cv.LINE_AA)
        for p in (l, r):
            cv.circle(canvas, p, 4 * s, (46, 158, 255), 2 * s, cv.LINE_AA)
    return canvas


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first")
    cli.add_argument("second")
    cli.add_argument(
        "--adapter", type=Path, help="Two fine-tuned coarse layers from train.py"
    )
    cli.add_argument("--output", type=Path, default=Path("output"))
    cli.add_argument(
        "--tiled",
        action="store_true",
        help="Locate shifted overlap before matching tiles",
    )
    cli.add_argument(
        "--adaptive",
        action="store_true",
        help="Retry rejected pairs at 0.05 with the augmented checkpoint",
    )
    args = cli.parse_args()
    if args.adaptive and args.adapter is None:
        args.adapter = ROOT / "output/adaptation/augmented.pt"
    if args.adapter and not args.adapter.is_file():
        cli.error(
            "Missing adapter. Run prepare.py and train.py first or specify an existing --adapter file."
        )
    a, b = read(args.first), read(args.second)
    net = loftr(args.adapter)
    if args.adaptive:
        net.coarse_matching.thr = 0.04999
        pairs, cutoff = adaptive(net, a, b, args.tiled)
    else:
        pairs = (tiled if args.tiled else match)(net, a, b)
        cutoff = 0.5
    shift = displacement(pairs)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "matches.json").write_text(
        json.dumps(
            {
                "columns": ["x1", "y1", "x2", "y2", "confidence"],
                "matches": pairs.tolist(),
                "confidence_cutoff": cutoff,
                "shift_b_minus_a_px": None if shift is None else shift.tolist(),
            }
        )
    )
    if not cv.imwrite(str(args.output / "matches.jpg"), draw(a, b, pairs)):
        raise OSError("Cannot save preview")
    print(len(pairs), "matches")
