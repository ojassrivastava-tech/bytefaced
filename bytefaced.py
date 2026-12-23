"""Paints a video with the text of its own source code.

python bytefaced.py input.mp4 output.mp4
python bytefaced.py input.mp4 output.mp4 --phone
"""
import argparse
import os
import subprocess
import tempfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, CW, CH = 1920, 1080, 14, 26
ASSEMBLE, SHOCK, OUTRO, CHUNK, BLUR = 28, 12, 20, 10, 8
SCROLL = 1.0  # Pixels per frame: slow enough to read.
ICE = np.float32((1.0, .86, .62))
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONTS = ("consolab.ttf", "Menlo.ttc", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf")
MODEL = Path(__file__).with_name("selfie_segmenter.tflite")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"


def set_size(w, h):
    global W, H, COLS, ROWS
    W, H = w, h
    COLS, ROWS = -(-W // CW), -(-H // CH)


def mono_font(size):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def code_page():
    """This file as one tall image of text that wraps around when it scrolls."""
    with open(__file__, encoding="utf-8") as f:
        stream = "  ".join(line.strip() for line in f if line.strip()) + "  "
    rows = [stream[k:k + COLS].ljust(COLS) for k in range(0, len(stream), COLS)]
    font = mono_font(24)
    page = Image.new("L", (COLS * CW, len(rows) * CH))
    pen = ImageDraw.Draw(page)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            pen.text((c * CW + CW / 2, r * CH + CH / 2), ch, 255, font, anchor="mm")
    return np.float32(page)[:, :W] / 255


def beats(src, count, fps):
    """Bass hits in the song, from 0 to 1 for every frame."""
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", src, "-af", "lowpass=f=130", "-ac", "1", "-ar", "6000",
                          "-f", "s16le", "-"], capture_output=True).stdout
    a, step = np.abs(np.frombuffer(raw, np.int16).astype(np.float32)), 6000 / fps
    env = np.array([a[int(i * step):int((i + 1) * step) + 1].mean() if int(i * step) < len(a) else 0 for i in range(count)])
    rise = np.maximum(0, np.diff(env, prepend=env[:1]))
    rise = np.clip(rise / (np.percentile(rise, 96) + 1e-6), 0, 1)
    out, level = np.zeros(count, np.float32), 0
    for i in range(count):
        level = max(level * .8, rise[i])
        out[i] = level
    return out


def follow(track, fallback):
    """Smooth one coordinate of the face over a shot, ignoring false detections."""
    good = np.isfinite(track)
    if good.mean() < .25:
        return np.full(len(track), fallback)
    good &= np.abs(np.nan_to_num(track, nan=9) - np.nanmedian(track)) < .14
    track = np.interp(np.arange(len(track)), np.flatnonzero(good), track[good])
    k = np.exp(-(np.arange(-40, 41) / 14) ** 2 / 2)
    return np.convolve(np.pad(track, 40, mode="edge"), k / k.sum(), "valid")


def person_masks(frames):
    """Ask the segmentation model where the person is in each frame."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if not MODEL.exists():
        print("Downloading the person model (one time)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    options = vision.ImageSegmenterOptions(BaseOptions(model_asset_buffer=MODEL.read_bytes()), output_confidence_masks=True)
    with vision.ImageSegmenter.create_from_options(options) as model:
        for f in frames:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            yield np.squeeze(model.segment(image).confidence_masks[-1].numpy_view()).astype(np.float32).copy()


def analyse(src):
    """Find the cuts, the exposure, the face and the person in every frame."""
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    finder = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    frames, faces, bright, cuts, prev = [], [], [], [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        scale = 416 / max(f.shape[:2])  # A small copy is enough for the analysis.
        f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        tiny = cv2.resize(g, (64, 64)).astype(np.float32)
        if prev is None or (np.abs(tiny - prev).mean() > 25 and len(frames) - cuts[-1] >= 12):
            cuts.append(len(frames))
        prev = tiny
        found = finder.detectMultiScale(cv2.equalizeHist(g), 1.1, 6, minSize=(36, 36))
        if len(found):
            x, y, w, h = max(found, key=lambda b: b[2])
            faces.append(((x + w / 2) / g.shape[1], (y + h * .62) / g.shape[0]))
        else:
            faces.append((np.nan, np.nan))
        bright.append(np.percentile(g, 97) / 255)
        frames.append(f)
    n = len(frames)
    if not n:
        raise SystemExit("Could not read that video.")
    faces, centre = np.array(faces), np.zeros((n, 2))
    level, skin, masks = np.ones(n), np.ones(n), []
    for a, b in zip(cuts, cuts[1:] + [n]):
        level[a:b] = np.clip(np.median(bright[a:b]), .3, 1)
        centre[a:b, 0] = follow(faces[a:b, 0], .5)
        centre[a:b, 1] = follow(faces[a:b, 1], .36) + .04
        lit = [np.uint8(np.clip((f / 255. / level[a]) ** .8, 0, 1) * 255) for f in frames[a:b]]
        soft = list(person_masks(lit))
        for j in range(b - a):
            m = np.mean(soft[max(0, j - 1):j + 2], 0)
            guide = np.float32(cv2.cvtColor(frames[a + j], cv2.COLOR_BGR2GRAY)) / 255
            m = cv2.ximgproc.guidedFilter(guide, m, 6, .002)
            masks.append(np.uint8(255 * smooth(.5, .82, m)))
        top = [np.percentile(frames[i].max(2)[masks[i] > 200], 90) / 255 for i in range(a, b) if (masks[i] > 200).sum() > 400]
        skin[a:b] = np.clip(np.median(top), .4, 1) if top else level[a]  # Expose for the person, not the sky.
    return dict(cuts=np.array(cuts), centre=centre, level=level, skin=skin, beat=beats(src, n, fps), fps=fps), np.array(masks)


def fly_in(layer, glyphs, centre, i):
    """Opening: every letter swirls in from deep space and locks into the person."""
    rng = np.random.default_rng(7)
    shape = (ROWS + 1, COLS)
    chance, depth, spread = rng.random(shape), rng.random(shape) ** 3, rng.normal(0, 1, (*shape, 2))
    off, canvas = int(i * SCROLL) % CH, np.zeros_like(layer)
    solid = np.pad(glyphs[..., 0], ((off, 2 * CH), (0, CW)))
    cells = solid[:shape[0] * CH, :COLS * CW].reshape(shape[0], CH, COLS, CW).mean((1, 3))
    r, c = np.nonzero(cells > .012)
    home = np.stack([c * CW, r * CH - off], 1).astype(np.float32)
    arm = home - centre
    far = np.hypot(*arm.T) / 900
    for blur in range(BLUR):  # Many moments per frame give real motion blur.
        t = (i + .45 * blur / BLUR) / ASSEMBLE
        u = np.clip((t - .3 * np.clip(far, 0, 1) - .15 * chance[r, c]) / .55, 0, 1)
        k = (1 - u) ** 3
        turn, reach = 1.9 * k, 1 + k * (.5 + 1.6 * chance[r, c])
        x = arm[:, 0] * np.cos(turn) - arm[:, 1] * np.sin(turn)
        y = arm[:, 0] * np.sin(turn) + arm[:, 1] * np.cos(turn)
        px = centre[0] + x * reach + spread[r, c, 0] * 420 * k
        py = centre[1] + y * reach + spread[r, c, 1] * 260 * k
        gain = 1 + 1.5 * np.sqrt(k) * (1 - .5 * k)  # Letters burn brighter while they fly.
        size = 1 + 4.5 * depth[r, c] * k
        for j in range(len(r)):
            hx, hy = int(home[j, 0]), int(home[j, 1])
            y0, y1, x1 = max(0, hy), min(H, hy + CH), min(W, hx + CW)
            bit = layer[y0:y1, hx:x1] * (1 - k[j]) + glyphs[y0:y1, hx:x1] * ICE * k[j] * 1.1
            if size[j] > 1.15:
                bit = cv2.resize(bit, None, fx=float(size[j]), fy=float(size[j]), interpolation=cv2.INTER_LINEAR) * .75
            bh, bw = bit.shape[:2]
            tx, ty = int(round(px[j])), int(round(py[j])) + y0 - hy
            ax, ay, bx, by = max(0, tx), max(0, ty), min(W, tx + bw), min(H, ty + bh)
            if ax < bx and ay < by:
                canvas[ay:by, ax:bx] += bit[ay - ty:by - ty, ax - tx:bx - tx] * (gain[j] / BLUR)
    return canvas


def shockwave(out, centre, s):
    """A ring that bends and lights the picture as the last letters lock in."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - centre[0], yy - centre[1]
    dist = np.sqrt(dx * dx + dy * dy) + 1
    ring = np.exp(-((dist - 120 - 1500 * s) / 70) ** 2) * (1 - s)
    out = cv2.remap(out, xx - dx / dist * ring * 46, yy - dy / dist * ring * 46, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out * (1 + .55 * ring[..., None] + .22 * (1 - s) ** 4) + ICE * .13 * ring[..., None]


def paint(frame, i, A, page):
    """One finished frame: the picture shows through the letters."""
    n, h, w = len(A["level"]), *frame.shape[:2]
    since = i - max(c for c in A["cuts"] if c <= i)
    z = 1 + (.075 * .74 ** since if i >= ASSEMBLE else 0) + .012 * A["beat"][i]  # Punch in on cuts, breathe on the bass.
    zoom = max(W / w, H / h)
    cx, cy = A["centre"][i]
    x = float(np.clip(cx * w - W / zoom * .5, 0, w - W / zoom))
    y = float(np.clip(cy * h - H / zoom * .56, 0, h - H / zoom))
    view = np.float32([[z * zoom, 0, W / 2 * (1 - z) - x * z * zoom], [0, z * zoom, H / 2 * (1 - z) - y * z * zoom]])
    frame = cv2.bilateralFilter(frame, 5, 18, 3)
    mask = A["masks"][i]
    fit = np.float32([[w / mask.shape[1], 0, 0], [0, h / mask.shape[0], 0], [0, 0, 1]])
    im = np.float32(cv2.warpAffine(frame, view, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)) / 255
    who = np.float32(cv2.warpAffine(mask, view @ fit, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)) / 255
    scene, im = np.clip(im / A["level"][i], 0, 1), np.clip(im / A["skin"][i], 0, 1)
    if A["level"][i] < .6:
        im = im ** .8
    small = cv2.resize(im, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    wide = cv2.resize(scene, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    im = np.clip(im + .55 * (im - cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (W, H))), 0, 1)

    # Every letter gets one colour and one brightness, and is either fully there or not at all.
    glow = 1 + .22 * A["beat"][i]
    night = A["level"][i] < .6
    off = int(i * SCROLL)
    ink = page[(np.arange(H) + off) % len(page)][..., None]
    halo = cv2.resize(cv2.GaussianBlur(cv2.resize(who, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 3.5), (W, H))
    rim = np.clip(who * (1 - halo) * 2, 0, 1) * (.9 if night else .45)
    tone, cover, edge = per_letter(im, off), per_letter(who, off), per_letter(rim, off)
    top = tone.max(2, keepdims=True)
    grey = tone.mean(2, keepdims=True)
    hue = np.clip(grey + 1.45 * (tone - grey), 0, 1) / np.maximum(top, .05)
    light = .42 + .64 * smooth(.08, .78, top)
    letters = np.clip(hue, 0, 1) * light * glow + ICE * edge * .35
    shown = ink * smooth(.45, .7, cover)
    who, rim = who[..., None], rim[..., None]

    # Background: soft, dark and cool, so only the person carries code.
    back = cv2.resize(cv2.GaussianBlur(wide, (0, 0), 2.2), (W, H))
    back = back / (1 + 1.5 * back) * np.float32((.66, .57, .50))
    yy, xx = np.ogrid[-1:1:H * 1j, -1:1:W * 1j]
    back = back * np.float32(1 - .55 * np.clip(xx ** 2 * .6 + yy ** 2 * .5, 0, 1))[..., None]
    under = who * (im * .40 + ICE * rim * .10) * (1 - shown)
    if i < ASSEMBLE:
        ys, xs = np.nonzero(who[::8, ::8, 0] > .5)
        centre = np.float32((xs.mean() * 8, ys.mean() * 8)) if len(xs) else np.float32((W / 2, H / 2))
        set_in = float(smooth(.55, 1, i / ASSEMBLE))
        out = back * (1 - who) * (.15 + .85 * set_in) + under * set_in + fly_in(letters * shown, shown, centre, i)
    else:
        out = back * (1 - who) + under + letters * shown
        if i < ASSEMBLE + SHOCK:
            out = shockwave(out, np.float32((W / 2, H * .45)), (i - ASSEMBLE) / SHOCK)
    kick = .5 ** since if i >= ASSEMBLE else 0
    if kick > .1:
        s = int(9 * kick)
        out = np.dstack([np.roll(out[..., 0], -s, 1), out[..., 1], np.roll(out[..., 2], s, 1)]) * (1 + .3 * kick)
    q = cv2.resize(np.maximum(out - .6, 0), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    out = out + cv2.resize(cv2.GaussianBlur(q, (0, 0), 5), (W, H)) * .4 * glow
    out = out * float(np.clip((n - 1 - i) / OUTRO, 0, 1))
    return np.uint8(np.clip(out + .012, 0, 1) * 255)


def per_letter(img, off):
    """Average the picture over each letter cell, following the scroll, and spread it back out."""
    off %= CH
    grid = cv2.copyMakeBorder(img, off, (ROWS + 1) * CH - H - off, 0, COLS * CW - W, cv2.BORDER_REPLICATE)
    cells = cv2.resize(grid, (COLS, ROWS + 1), interpolation=cv2.INTER_AREA)
    flat = cv2.resize(cells, grid.shape[1::-1], interpolation=cv2.INTER_NEAREST)[off:off + H, :W]
    return flat if flat.ndim == 3 else flat[..., None]


def setup(src, folder, size):
    global SHARED
    set_size(*size)
    cv2.setNumThreads(2)
    with np.load(f"{folder}/analysis.npz") as f:
        A = {k: f[k] for k in f.files}
    A["masks"] = np.load(f"{folder}/masks.npy", mmap_mode="r")
    SHARED = A, code_page(), cv2.VideoCapture(src)


def work(job):
    A, page, cap = SHARED
    cap.set(cv2.CAP_PROP_POS_FRAMES, job[0])
    return [paint(cap.read()[1], i, A, page).tobytes() for i in range(*job)]


def main():
    p = argparse.ArgumentParser(description="Paint a video with the text of its own source code.")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--phone", action="store_true", help="1080x1920 instead of 1920x1080")
    p.add_argument("--workers", type=int, default=max(1, min(5, (os.cpu_count() or 2) // 2)))
    a = p.parse_args()
    size = (1080, 1920) if a.phone else (1920, 1080)
    with tempfile.TemporaryDirectory() as folder:
        print("Looking for cuts, faces and people...")
        info, masks = analyse(a.input)
        n = len(masks)
        np.savez(f"{folder}/analysis.npz", **info)
        np.save(f"{folder}/masks.npy", masks)
        out = subprocess.Popen(
            [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(info["fps"]), "-i", "-", "-i", a.input, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
             "-preset", "fast", "-crf", "15", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-shortest",
             "-movflags", "+faststart", a.output], stdin=subprocess.PIPE)
        jobs, done = [(k, min(n, k + CHUNK)) for k in range(0, n, CHUNK)], 0
        with Pool(a.workers, setup, (a.input, folder, size)) as pool:
            for part in pool.imap(work, jobs):
                for frame in part:
                    out.stdin.write(frame)
                done += len(part)
                print(f"\rframe {done}/{n}", end="", flush=True)
        out.stdin.close()
        if out.wait():
            raise SystemExit("\nFFmpeg could not write the video.")
    print("\nSaved", a.output)


if __name__ == "__main__":
    main()
