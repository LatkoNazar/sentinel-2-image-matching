"""Optional neural matchers. Each backend returns native pixel pairs."""

import hashlib
import sys
from urllib.request import urlretrieve

import torch

from .benchmark import ROOT, cv, preprocess, run

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)


def loftr():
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
    return model.eval().to(DEVICE)


def tensor(img):
    return torch.from_numpy(img).to(DEVICE, dtype=torch.float32)[None, None] / 255.0


def backend(method):
    if method == "lightglue":
        from lightglue import LightGlue, SuperPoint

        encoder = SuperPoint(max_num_keypoints=1024).eval().to(DEVICE)
        matcher = LightGlue(features="superpoint").eval().to(DEVICE)

        @torch.inference_mode()
        def match(a, b):
            x, y = [
                encoder.extract(tensor(preprocess(im, "gray")), resize=None)
                for im in (a, b)
            ]
            indices = matcher({"image0": x, "image1": y})["matches"][0]
            return (
                torch.cat(
                    [
                        x["keypoints"][0, indices[:, 0]],
                        y["keypoints"][0, indices[:, 1]],
                    ],
                    dim=1,
                )
                .cpu()
                .numpy()
            )

        return match
    net = loftr()
    if method.startswith("adapted"):
        net.backbone.layer3_outconv.load_state_dict(
            torch.load(
                ROOT / f"models/{method}.pt", weights_only=True, map_location="cpu"
            )
        )

    @torch.inference_mode()
    def match(a, b):
        x, y = [
            tensor(
                preprocess(
                    cv.resize(im, (384, 384), interpolation=cv.INTER_AREA),
                    "clahe"
                    if method == "loftr-clahe"
                    else ("red" if method == "loftr-red" else "gray"),
                )
            )
            for im in (a, b)
        ]
        out = net({"image0": x, "image1": y})
        pts = torch.cat([out["keypoints0"], out["keypoints1"]], dim=1)
        return (pts.cpu().numpy() + 0.5) * a.shape[0] / 384 - 0.5

    return match


if __name__ == "__main__":
    method = sys.argv[1]
    match = backend(method)
    for split in ["val", "test"]:
        run(method, match, band="B04" if method == "loftr-red" else "TCI", split=split)
