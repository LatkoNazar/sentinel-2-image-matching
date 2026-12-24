"""Render actual LoFTR observations. Only the final clip moves the windows."""

import json
import subprocess

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inference import ROOT, draw, loftr, match, read, spread, tiled

D = ROOT / "results"


def font(face, size):
    return ImageFont.truetype(face + ".ttf", size)


mono = font("DejaVuSansMono", 19)
title = font("DejaVuSerif", 36)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def render():
    D.mkdir(exist_ok=True)
    net = loftr()
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-r",
            "30",
            "-s",
            "1600x960",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(D / "seasons.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for scene, (a, b, label, duration) in enumerate(
        [
            (
                "samples/test-20160830.png",
                "samples/test-20161026.png",
                "Summer  /  Autumn",
                5,
            ),
            (
                "seasonal/test1-spring-TCI.png",
                "seasonal/test1-winter-TCI.png",
                "Spring  /  Winter",
                5,
            ),
            (
                "samples/shift-summer.png",
                "samples/shift-autumn.png",
                "Summer  /  Autumn     ·     25% overlap",
                8,
            ),
        ]
    ):
        a, b = read(ROOT / a), read(ROOT / b)
        pairs = (tiled if scene == 2 else match)(net, a, b)
        if len(pairs) < 18:
            raise RuntimeError("Insufficient matches for the recorded example")
        if scene == 0:
            cv.imwrite(str(D / "matches.jpg"), draw(a, b, pairs))
            (D / "matches.json").write_text(json.dumps(pairs.round(3).tolist()))
        pts = spread(pairs, 18)
        s = 768 / len(a)
        shift = np.median(pairs[:, :2] - pairs[:, 2:4], 0) * s
        print(label, len(pairs), shift, flush=True)
        pts = pts[np.argsort(pts[:, 1]), :4] * s
        a, b = [cv.resize(im, (768, 768)) for im in (a, b)]
        base = Image.new("RGB", (1600, 960), "#0d1117")
        txt = ImageDraw.Draw(base)
        txt.text(
            (28, 17),
            "SENTINEL-2    /    T36UYA      +      LoFTR OUTDOOR",
            font=mono,
            fill="#ffad58",
        )
        txt.text((28, 48), label, font=title, fill="#f1f5fa")
        txt.text(
            (1570, 24), f"0{scene + 1}   /   03", font=mono, anchor="ra", fill="#a9bed5"
        )
        txt.text(
            (1570, 62),
            f"{len(pairs):,} matches",
            font=mono,
            anchor="ra",
            fill="#70dadf",
        )
        txt.text(
            (26, 915),
            "Modified Copernicus Sentinel data  /  2016, 2019",
            font=mono,
            fill="#a9bed5",
        )
        base = cv.cvtColor(np.array(base), cv.COLOR_RGB2BGR)
        dates = [
            ("30 AUG 2016", "26 OCT 2016"),
            ("07 APR 2019", "05 DEC 2016"),
            ("30 AUG 2016", "26 OCT 2016"),
        ][scene]
        for frame in range(duration * 30):
            t = frame / 30
            k = ease((t - 3.5) / 2) if scene == 2 else 0
            l = round(24 + (392 - shift[0] / 2) * k)
            r = round(808 - (392 - shift[0] / 2) * k)
            canvas = base.copy()
            canvas[108:876, l : l + 768] = a
            canvas[108:876, r : r + 768] = b
            width = l + 768 - r
            if width > 0:
                alpha = np.linspace(0, 1, width, dtype="f")[None, :, None]
                canvas[108:876, r : l + 768] = (
                    a[:, -width:] * (1 - alpha) + b[:, :width] * alpha
                )
            if k < 1:
                overlay = canvas.copy()
                for i, (x, y, u, v) in enumerate(pts):
                    q = ease((t + 0.65 - i * 0.093) / 0.56)
                    if not q:
                        continue
                    p1 = (round(l + x), round(108 + y))
                    p2 = (round(r + u), round(108 + v))
                    end = tuple(
                        np.rint(np.array(p1) * (1 - q) + np.array(p2) * q).astype(int)
                    )
                    cv.line(overlay, p1, end, (225, 197, 70), 1, cv.LINE_AA)
                    for p in [p1, p2]:
                        cv.circle(overlay, p, 5, (45, 157, 255), 3, cv.LINE_AA)
                cv.addWeighted(overlay, 1 - k, canvas, k, 0, canvas)
            for date, origin, season in zip(dates, [l, r], ["A", "B"]):
                offset = origin + 12 if season == "A" else origin + 564
                cv.rectangle(
                    canvas, (offset, 120), (offset + 192, 154), (23, 17, 13), -1
                )
                cv.putText(
                    canvas,
                    season + "   /   " + date,
                    (offset + 10, 143),
                    0,
                    0.53,
                    (240, 232, 220),
                    1,
                    cv.LINE_AA,
                )
            msg = (
                "18 correspondences shown"
                if not k
                else f"Move B right   {shift[0] / s:.2f} px     /     25% overlap"
            )
            cv.putText(
                canvas,
                msg,
                (1566 - cv.getTextSize(msg, 0, 0.68, 1)[0][0], 932),
                0,
                0.68,
                (224, 203, 140),
                1,
                cv.LINE_AA,
            )
            if scene == 0 and frame == 100:
                cv.imwrite(str(D / "poster.jpg"), canvas)
            proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    render()
