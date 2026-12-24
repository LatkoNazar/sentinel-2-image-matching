"""Render the stored LoFTR matches. Recompute them first with python mosaic.py."""

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
D = ROOT / "results"
DATA = json.loads((D / "mosaic.json").read_text())
TW, TH = DATA["step"]
FPS = 30
SECONDS = 26
INK = (23, 17, 13)
AQUA = (218, 219, 85)
AMBER = (68, 163, 255)
AA = cv.LINE_AA
cv.setNumThreads(2)


def source(name):
    x = cv.imread(str(ROOT / f"samples/{name}.png"))
    if x is None:
        raise OSError(name)
    # The same display stretch on each source, after the matcher has run.
    return cv.LUT(
        x, np.clip((np.arange(256) / 255) ** 0.82 * 265, 0, 255).astype(np.uint8)
    )


pair = [source("shift-" + s) for s in ("summer", "autumn")]
tiles = [source(f"mosaic-{i}") for i in range(4)]


def ease(z):
    z = max(0, min(z, 1))
    return z * z * z * (10 + z * (-15 + 6 * z))


def between(t, a, b):
    return ease((t - a) / (b - a))


def point(x, y):
    return round(x), round(y)


@lru_cache(maxsize=12)
def backdrop(title, meta, num):
    bg = Image.new("RGB", (1600, 960), "#0d1117")
    g = ImageDraw.Draw(bg)
    mono = ImageFont.truetype("DejaVuSansMono.ttf", 19)
    serif = ImageFont.truetype("DejaVuSerif.ttf", 38)
    for x in range(0, 1601, 40):
        g.line((x, 100, x, 890), fill="#141d26")
    for y in range(100, 891, 40):
        g.line((0, y, 1600, y), fill="#141d26")
    g.text(
        (30, 13),
        "SENTINEL-2     /     T36UYA      +      LoFTR OUTDOOR",
        font=mono,
        fill="#ffaf60",
    )
    g.text((28, 41), title, font=serif, fill="#f1f5fa")
    g.text((1570, 13), f"0{num}   /   05", font=mono, anchor="ra", fill="#93abbf")
    g.text((1570, 56), meta, font=mono, anchor="ra", fill="#67e3dd")
    g.text(
        (28, 909), "Modified Copernicus Sentinel data (2016)", font=mono, fill="#a5b8cb"
    )
    return cv.cvtColor(np.asarray(bg), cv.COLOR_RGB2BGR)


def label(frame, x, y, txt):
    w = cv.getTextSize(txt, 0, 0.56, 1)[0][0] + 28
    cv.rectangle(frame, (x, y), (x + w, y + 35), INK, -1)
    cv.putText(frame, txt, (x + 14, y + 24), 0, 0.56, (249, 236, 219), 1, AA)


def merge(a, b, step, axis=1):
    if axis == 0:
        return cv.transpose(merge(cv.transpose(a), cv.transpose(b), step))
    h, w = a.shape[:2]
    z = np.full((h, w + step, 3), INK, np.uint8)
    z[:, :w] = a
    z[:, step:] = b
    if step < w:
        n = w - step
        f = np.linspace(0, 1, n, dtype=np.float32)
        f = (f * f * (3 - 2 * f))[None, :, None]
        z[:, step:w] = (a[:, step:] * (1 - f) + b[:, :n] * f).round()
    return z


def links(canvas, key, first, second, scale, t, fade, vertical=False):
    pts = np.array(DATA[key]["points"])[:, :4]
    pts = pts[pts[:, 0 if vertical else 1].argsort()]
    if fade <= 0 or t < 0:
        return
    layer = canvas.copy()
    for i, (x, y, u, v) in enumerate(pts * scale):
        r = between(t, 0.047 * i, 0.047 * i + 0.52)
        if r <= 0:
            continue
        p = point(first[0] + x, first[1] + y)
        q = point(second[0] + u, second[1] + v)
        end = point(p[0] + (q[0] - p[0]) * r, p[1] + (q[1] - p[1]) * r)
        cv.line(layer, p, end, (49, 44, 28), 4, AA)
        cv.line(layer, p, end, AQUA, 2, AA)
        for a in (p, q):
            cv.circle(layer, a, 6, INK, 3, AA)
            cv.circle(layer, a, 5, AMBER, 2, AA)
    cv.addWeighted(layer, fade, canvas, 1 - fade, 0, canvas)


def pair_frame(t):
    dx = abs(DATA["pair"]["delta"][0])
    k = between(t, 1.6, 4.8)
    size = 752
    step = round(788 * (1 - k) + size * dx / 1024 * k)
    parts = [cv.resize(a, (size, size), interpolation=cv.INTER_AREA) for a in pair]
    x = (1600 - size - step) // 2
    y = 118
    frame = backdrop(
        "Two views, one shoreline",
        f"{DATA['pair']['count']:,} matches    /    25% overlap",
        1,
    ).copy()
    frame[y : y + size, x : x + step + size] = merge(*parts, step)
    links(
        frame,
        "pair",
        (x, y),
        (x + step, y),
        size / 1024,
        t + 0.5,
        1 - between(t, 3.8, 4.8),
    )
    label(frame, x + 12, y + 12, "A   /   30 AUG 2016")
    label(frame, x + step + size - 201, y + 12, "B   /   26 OCT 2016")
    if t >= 4.8:
        # Mark the shared strip as the two dates blend.
        for col in [x + step, x + size]:
            for pos in range(y, y + size, 12):
                cv.line(frame, (col, pos), (col, pos + 5), AQUA, 1, AA)
        label(frame, 722, 810, "256 px shared")
    return frame, f"Move B right   /   {dx:.2f} px"


def four_frame(t):
    a = between(t, 9.1, 11.9)
    b = between(t, 12.5, 15.3)
    c = between(t, 16.7, 20.1)
    zoom = between(t, 20.5, 23.7)
    w = round(600 + 204 * zoom)
    scale = w / 1152
    h = round(672 * scale)
    sx, sy = round(TW * scale), round(TH * scale)
    upper, lower = [round((w + 222) * (1 - k) + sx * k) for k in (a, b)]
    stride = round((h + 56) * (1 - c) + sy * c)
    top = (990 - h - stride) // 2
    origins = []
    parts = [cv.resize(im, (w, h), interpolation=cv.INTER_AREA) for im in tiles]
    if t < 11.9:
        stage = 2
        title = "Join the upper pair"
        meta = f"{DATA['01']['count']:,} matches    /    A + B"
    elif t < 15.5:
        stage = 3
        title = "Join the lower pair"
        meta = f"{DATA['23']['count']:,} matches    /    C + D"
    elif t < 20.3:
        stage = 4
        title = "Align the two rows"
        meta = f"{DATA['02']['count'] + DATA['13']['count']:,} matches    /    A + C, B + D"
    else:
        stage = 5
        title = "Four windows, one mosaic"
        meta = f"{1152 + TW:,} × {672 + TH:,} px    /    10 m per pixel"
    frame = backdrop(title, meta, stage).copy()
    rows = []
    for j, step in enumerate((upper, lower)):
        left = (1600 - w - step) // 2
        origins.extend([(left, top + j * stride), (left + step, top + j * stride)])
        rows.append(merge(parts[2 * j], parts[2 * j + 1], step))
    if stride >= h:
        for j, z in enumerate(rows):
            x, y = origins[j * 2]
            frame[y : y + h, x : x + z.shape[1]] = z
    else:
        x, y = origins[0]
        z = merge(*rows, stride, axis=0)
        frame[y : y + z.shape[0], x : x + z.shape[1]] = z
    for key, start, end in [
        ("01", 7.1, 11.9),
        ("23", 11.45, 15.3),
        ("02", 15.35, 20.1),
        ("13", 15.35, 20.1),
    ]:
        if start <= t <= end:
            i, j = map(int, key)
            links(
                frame,
                key,
                origins[i],
                origins[j],
                scale,
                t - start,
                1 - between(t, end - 1, end),
                j - i == 2,
            )
    for i, (x, y) in enumerate(origins):
        date = "AUG" if i in (0, 3) else "OCT"
        if t < 22:
            label(
                frame,
                x + (w - 136 if i % 2 else 10),
                y + (h - 45 if i > 1 else 10),
                f"{chr(65 + i)}   /   {date}",
            )
    if stage == 5 and t < 23:
        alpha = 1 - between(t, 21, 23)
        overlay = frame.copy()
        for x, y in origins:
            cv.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), AQUA, 1, AA)
        cv.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame, [
        "",
        "",
        f"Horizontal step   /   {TW} px",
        f"Horizontal step   /   {TW} px",
        f"Vertical step   /   {TH} px",
        "30 August + 26 October   /   2016",
    ][stage]


def render(t):
    frame, msg = pair_frame(t) if t < 7 else four_frame(t)
    tw = cv.getTextSize(msg, 0, 0.68, 1)[0][0]
    cv.putText(frame, msg, (1570 - tw, 928), 0, 0.68, (232, 220, 168), 1, AA)
    cv.line(frame, (30, 949), (1570, 949), (68, 55, 42), 2)
    cv.line(frame, (30, 949), (30 + round(t / SECONDS * 1540), 949), AQUA, 2)
    if abs(t - 7) < 0.28:
        frame = cv.addWeighted(
            frame,
            ease(abs(t - 7) / 0.28),
            np.full_like(frame, INK),
            1 - ease(abs(t - 7) / 0.28),
            0,
        )
    return frame


if __name__ == "__main__":
    if "--preview" in sys.argv:
        for t in [1, 5, 9, 12.5, 16.6, 19, 21, 25]:
            cv.imwrite(f"/tmp/s2-{t}.jpg", cv.resize(render(t), (640, 384)))
    else:
        cv.imwrite(str(D / "poster.jpg"), render(8.95))
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-s",
                "1600x960",
                "-pix_fmt",
                "bgr24",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "5",
                "-crf",
                "16",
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
        with proc.stdin:
            for n in range(SECONDS * FPS):
                proc.stdin.write(render(n / FPS).tobytes())
        if proc.wait():
            raise RuntimeError("Video encoding failed")
