"""Paired RGB versus replicated grayscale using identical frozen RoMa weights."""

from PIL import Image
from romatch import roma_outdoor

from .benchmark import cv, run
from .deep import DEVICE, ROOT, hashlib, torch, urlretrieve


def get(name, url, sha):
    p = ROOT / f"data/weights/{name}.pth"
    p.parent.mkdir(exist_ok=True, parents=True)
    if not p.exists():
        urlretrieve(url, p)
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError("Checksum failure")
    return torch.load(p, map_location="cpu", mmap=True, weights_only=True)


def build():
    return roma_outdoor(
        device=DEVICE,
        coarse_res=392,
        upsample_preds=False,
        symmetric=False,
        use_custom_corr=False,
        weights=get(
            "roma",
            "https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth",
            "c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba",
        ),
        dinov2_weights=get(
            "dino",
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
            "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
        ),
    )


def backend(net, gray):
    @torch.inference_mode()
    def match(a, b):
        x, y = [
            Image.fromarray(
                cv.cvtColor(im, cv.COLOR_BGR2GRAY if gray else cv.COLOR_BGR2RGB)
            ).convert("RGB")
            for im in [a, b]
        ]
        warp, certainty = net.match(x, y, device=DEVICE)
        assert (
            warp.ndim == 4 and warp.shape[0] == 1 and certainty.shape == warp.shape[:3]
        )
        warp, certainty = warp[0], certainty[0]
        # Spatially regular sampling avoids overweighting a single confident roof or junction.
        coords = warp[4::8, 4::8][certainty[4::8, 4::8] > 0.05]
        return ((coords + 1) * 256 - 0.5).cpu().numpy()

    return match


if __name__ == "__main__":
    net = build()
    for gray in [False, True]:
        for split in ["val", "test"]:
            run("roma-gray" if gray else "roma-rgb", backend(net, gray), split=split)
