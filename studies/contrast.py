"""Spatially paired InfoNCE. Train only on train1..4, never the validation/test chips."""

import argparse
import json
import random

import torch.nn.functional as F
from torch import nn

from .benchmark import META, ROOT, load, preprocess, run
from .deep import DEVICE, loftr, tensor, torch


def small():
    layers = []
    for a, b, stride in [
        (1, 24, 2),
        (24, 32, 1),
        (32, 48, 2),
        (48, 64, 1),
        (64, 64, 1),
        (64, 64, 1),
    ]:
        layers.extend(
            [nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()]
        )
    return nn.Sequential(*layers, nn.Conv2d(64, 64, 1)).to(DEVICE)


def batches(n, aug):
    # Avoid no-data borders and completely white windows when constructing positives.
    aug_rng = random.Random(99)
    bank = {
        key: [tensor(preprocess(load(key, s), "gray")) for s in META["dates"]]
        for key in META["regions"]
        if key.startswith("train")
    }
    for _ in range(n):
        batch = []
        for retry in range(128):
            x, y = [random.randrange(385) for _ in range(2)]
            u, v = random.sample(random.choice(list(bank.values())), 2)
            pair = torch.cat([im[:, :, y : y + 128, x : x + 128] for im in [u, v]])
            if pair.amin() < 0.001 or pair.std(dim=(2, 3)).min() < 0.025:
                continue
            if aug:
                pair = pair.rot90(aug_rng.randrange(4), (-1, -2))
                if aug_rng.random() < 0.5:
                    pair = pair.flip(-1)
                pair = (
                    pair
                    ** torch.empty((2, 1, 1, 1), device=DEVICE).uniform_(0.65, 1.55)
                    + torch.randn_like(pair) * 0.015
                ).clamp(0, 1)
            batch.append(pair)
            if len(batch) == 4:
                break
        if len(batch) != 4:
            raise RuntimeError("No usable training pairs")
        yield torch.cat(batch)


def train(mode):
    random.seed(42)
    torch.manual_seed(42)
    adapter = mode.startswith("adapted")
    if adapter:
        net = loftr().backbone.requires_grad_(False)
        head = net.layer3_outconv.requires_grad_(True)
    else:
        head = net = small()
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=(0.00001 if mode == "adapted-low" else 0.0002) if adapter else 0.002,
    )
    history = []
    for batch in batches(100 if adapter else 400, mode != "plain"):
        maps = net(batch)
        features = maps[0] if adapter else maps
        z = F.normalize(features[:, :, 2:-2, 2:-2].flatten(2), dim=1)
        scores = z[::2].transpose(1, 2) @ z[1::2] / 0.07
        labels = torch.arange(scores.size(-1), device=DEVICE).expand(scores.size(0), -1)
        loss = (
            F.cross_entropy(scores, labels)
            + F.cross_entropy(scores.transpose(1, 2), labels)
        ) / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(round(loss.item(), 5))
    torch.save(
        {k: v.detach().cpu() for k, v in head.state_dict().items()},
        ROOT / f"models/{mode}.pt",
    )
    (ROOT / f"results/{mode}-loss.json").write_text(json.dumps(history) + "\n")
    print(mode, history[0], history[-1], flush=True)


def matcher(mode):
    net = small().eval()
    net.load_state_dict(
        torch.load(ROOT / f"models/{mode}.pt", weights_only=True, map_location="cpu")
    )

    @torch.inference_mode()
    def match(a, b):
        # 8 px sampling keeps the nearest-neighbour matrix within laptop GPU memory.
        feats = net(torch.cat([tensor(preprocess(x, "gray")) for x in [a, b]]))
        feats = F.normalize(feats[:, :, 4:-4:2, 4:-4:2].flatten(2), dim=1)
        sim = feats[0].T @ feats[1]
        score, idx = sim.max(1)
        keep = (
            (sim.argmax(0)[idx] == torch.arange(len(idx), device=DEVICE))
            .nonzero()
            .flatten()
        )
        keep = keep[score[keep].argsort(descending=True)[:300]]

        def xy(i):
            return torch.stack([i % 60, i // 60], dim=-1) * 8 + 16

        return torch.cat([xy(keep), xy(idx[keep])], 1).cpu().numpy().astype(float)

    return match


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plain", "augmented", "adapted", "adapted-low"])
    p.add_argument("--train", action="store_true")
    args = p.parse_args()
    if args.train:
        train(args.mode)
    if not args.mode.startswith("adapted"):
        match = matcher(args.mode)
        for split in ["val", "test"]:
            run(args.mode, match, split=split)
