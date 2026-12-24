"""Adapt the last self/cross pair of the LoFTR coarse transformer."""

import csv
import random

import rasterio
import torch.nn.functional as F
from rasterio.windows import Window

from inference import ROOT, cv, loftr, np, tensor, torch
from prepare import META

TRAIN = META["adaptation"]["train"]
VAL = META["adaptation"]["validation"]
OUT = ROOT / "output/adaptation"
SIZE = 256


def load(window):
    images = []
    for key in META["dates"].values():
        with rasterio.open(ROOT / "data/raw" / key.split("/")[-1]) as src:
            rgb = src.read(window=Window(*window)).transpose(1, 2, 0)
            images.append(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))
    return images


def indices(dx, dy):
    grid = np.arange((SIZE // 8) ** 2).reshape(SIZE // 8, -1)
    y, x = np.indices(grid.shape)
    keep = (
        (x + dx >= 0)
        & (x + dx < grid.shape[1])
        & (y + dy >= 0)
        & (y + dy < grid.shape[0])
    )
    return grid[keep], grid[y[keep] + dy, x[keep] + dx]


def sample(images, rng, aug=None):
    for _ in range(100):
        a, b = rng.sample(images, 2)
        x, y = [rng.randrange(96, n - SIZE - 96) for n in a.shape[::-1]]
        dx, dy = [rng.randint(-12, 12) for _ in range(2)]
        u, v = x - 8 * dx, y - 8 * dy
        left, right = a[y : y + SIZE, x : x + SIZE], b[v : v + SIZE, u : u + SIZE]
        if min(left.std(), right.std()) > 6 and min(left.min(), right.min()) > 0:
            break
    else:
        raise ValueError("No textured training pair")
    inputs = torch.cat([tensor(left), tensor(right)])
    if aug:
        inputs = torch.cat(
            [
                (
                    (im ** aug.uniform(0.7, 1.4)) * aug.uniform(0.8, 1.2)
                    + aug.uniform(-0.06, 0.06)
                ).clamp(0, 1)
                for im in inputs.split(1)
            ]
        )
    i, j = indices(dx, dy)
    return (
        inputs,
        torch.as_tensor(i, device=inputs.device),
        torch.as_tensor(j, device=inputs.device),
    )


def loss(net, batch):
    images, i, j = batch
    features = (
        net.extract_features(images)["coarse"].flatten(2).transpose(1, 2).contiguous()
    )
    a, b = net.loftr_coarse(*features.split(1))
    logits = (a[0] @ b[0].T) / (a.shape[-1] * net.coarse_matching.temperature)
    return (F.cross_entropy(logits[i], j) + F.cross_entropy(logits.T[j], i)) / 2


def run(name, images, validation, writer):
    torch.manual_seed(42)
    rng = random.Random(42)
    aug = random.Random(137) if name == "augmented" else None
    net = loftr().requires_grad_(False)
    layers = net.loftr_coarse.layers[-2:].requires_grad_(True)
    opt = torch.optim.AdamW(layers.parameters(), lr=1e-5)
    best = float("inf")
    history = []
    for step in range(401):
        if step:
            opt.zero_grad(set_to_none=True)
            value = loss(net, sample(images, rng, aug))
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                layers.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            history.append(value.item())
        if step % 100 == 0:
            with torch.no_grad():
                val = torch.stack([loss(net, b) for b in validation]).mean().item()
            row = [
                name,
                step,
                round(float(np.mean(history)), 6) if history else "",
                round(val, 6),
            ]
            print(row, flush=True)
            writer.writerow(row)
            history.clear()
            if step and val < best:
                torch.save(layers.state_dict(), OUT / f"{name}.pt")
                best = val


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    images = load(TRAIN)
    val = load(VAL)
    rng = random.Random(123)
    validation = [sample(val, rng) for _ in range(32)]
    with (OUT / "training.csv").open("w", buffering=1) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["variant", "step", "train_ce", "validation_ce"])
        for name in ["seasonal", "augmented"]:
            run(name, images, validation, writer)
