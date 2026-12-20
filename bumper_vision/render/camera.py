"""Make a clean render look like a robot camera or GoPro frame. Geometry is untouched, so labels still fit.

`b0495` lenses get their own sensor model: a cheap global shutter module without a GoPro's processing. It is a guess
from the data sheet, not a measurement.
"""

import cv2
import numpy as np


def _noise(rng, shape, grain):
    n = rng.standard_normal(shape).astype(np.float32)
    if grain > 0:
        n = cv2.GaussianBlur(n, (0, 0), grain)
        n /= n.std() + 1e-6
    return n


def _jpeg(image, quality):
    flags = [cv2.IMWRITE_JPEG_QUALITY, int(quality), cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
    return cv2.imdecode(cv2.imencode(".jpg", image, flags)[1], cv2.IMREAD_COLOR)


def _soft_corners(x, centre, edge, radius2):
    """Blur that grows from the middle of the lens to its corners."""
    near, far = cv2.GaussianBlur(x, (0, 0), centre), cv2.GaussianBlur(x, (0, 0), max(edge, centre))
    share = np.clip(radius2 / radius2.max(), 0, 1)[..., None]
    return near * (1 - share) + far * share


def _fringes(x, shift):
    """Red and blue magnified slightly differently from green, up to about a pixel at the corners."""
    h, w = x.shape[:2]
    for channel, sign in ((0, 1), (2, -1)):
        scale = 1 + sign * shift
        matrix = np.array([[scale, 0, (1 - scale) * w / 2], [0, scale, (1 - scale) * h / 2]])
        x[..., channel] = cv2.warpAffine(x[..., channel], matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return x


def _yuy2(image):
    """4:2:2 as sent over USB: one colour sample for every two pixels of a row."""
    h, w = image.shape[:2]
    luma = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    half = cv2.resize(luma[..., 1:], (w // 2, h), interpolation=cv2.INTER_AREA)
    luma[..., 1:] = cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(luma, cv2.COLOR_YCrCb2BGR)


def _robot_sensor(rng, image, lens):
    h, w = image.shape[:2]
    px = w / 640
    x = (image.astype(np.float32) / 255) ** 2.2
    warm, tint = np.clip(rng.normal(0, 0.09), -0.2, 0.2), np.clip(rng.normal(0.02, 0.05), -0.08, 0.14)
    # Fixed short exposures leave many frames dark, some blown out.
    stops = float(np.clip(rng.normal(-0.30, 0.55), -1.5, 0.9))
    x *= np.array([1 - warm, 1 + tint, 1 + warm], np.float32) * 2**stops
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    radius2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (w / 2) ** 2
    vignette = rng.uniform(0.05, 0.35) if lens == "b0495" else rng.uniform(0.15, 0.55)
    x *= (1 - vignette * radius2 / radius2.max())[..., None]
    bloom = rng.uniform(0.0, 0.16)
    bright = np.maximum(x - 0.75, 0)
    x += bloom * (cv2.GaussianBlur(bright, (0, 0), 4 * px) + cv2.GaussianBlur(bright, (0, 0), 20 * px))
    soft = float(rng.uniform(0.25, 0.7) if rng.random() < 0.8 else rng.uniform(0.7, 1.4))
    edge = soft * float(rng.uniform(1.0, 2.2))
    x = _soft_corners(x, soft * px, edge * px, radius2)
    x = _fringes(x, float(rng.normal(0, 0.0008)))
    level = 10 ** rng.uniform(-3.3, -1.95)
    sigma = np.sqrt(np.maximum(x, 0) * level * 0.12 + (level * 0.5) ** 2)
    x += sigma * (0.7 * _noise(rng, (h, w, 1), 0) + 0.7 * _noise(rng, (h, w, 3), rng.uniform(0.4, 0.9)))
    x += level * 0.07 * rng.standard_normal((h, 1, 1)).astype(np.float32)
    gamma = float(rng.uniform(1.9, 2.4))
    x = np.clip(x, 0, 1) ** (1 / gamma)
    gray = x @ np.array([0.114, 0.587, 0.299], np.float32)
    saturation = float(rng.uniform(0.75, 1.3))
    x = gray[..., None] + (x - gray[..., None]) * saturation
    sharp = float(rng.uniform(0.0, 0.8))
    x += sharp * np.clip(gray - cv2.GaussianBlur(gray, (0, 0), 1.0 * px), -0.12, 0.12)[..., None]
    out = _yuy2((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))
    quality = float(rng.uniform(40, 92)) if rng.random() < 0.6 else 100.0
    if quality < 100:
        out = _jpeg(out, quality)
    return out, {"kind": "robot_sensor", "stops": stops, "warm": float(warm), "soft": soft, "noise": float(level), "saturation": saturation, "sharp": sharp, "jpeg": quality}


def apply(image, seed, lens):
    if lens.startswith("b0495"):
        return _robot_sensor(np.random.default_rng([seed, 32]), image, lens)
    rng = np.random.default_rng([seed, 31])
    action = lens == "gopro" or rng.random() < 0.3
    look = {"kind": "gopro" if action else "robot_camera"}
    h, w = image.shape[:2]
    px = w / 640
    x = (image.astype(np.float32) / 255) ** 2.2

    warm, tint = np.clip(rng.normal(0, 0.055), -0.13, 0.13), np.clip(rng.normal(0.07, 0.03), 0.0, 0.14)
    stops = float(np.clip(rng.normal(-0.05, 0.25), -0.7, 0.6))
    x *= np.array([1 - warm, 1 + tint, 1 + warm], np.float32) * 2**stops

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    radius2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (w / 2) ** 2
    vignette = rng.uniform(0.0, 0.28)
    x *= (1 - vignette * radius2 / 1.3)[..., None]

    bloom = rng.uniform(0.0, 0.10)
    bright = np.maximum(x - 0.75, 0)
    x += bloom * (cv2.GaussianBlur(bright, (0, 0), 5 * px) + cv2.GaussianBlur(bright, (0, 0), 18 * px))

    soft = rng.uniform(0.25, 0.6) if action else rng.uniform(0.35, 1.0)
    if not action and rng.random() < 0.15:
        soft = rng.uniform(1.0, 1.7)
    x = cv2.GaussianBlur(x, (0, 0), soft * px)

    # Shot noise grows with signal; cheap cameras add blotchy chroma noise.
    level = rng.uniform(0.0002, 0.0018) if action else 10 ** rng.uniform(-3.2, -1.9)
    grain = rng.uniform(0.3, 0.8)
    sigma = np.sqrt(np.maximum(x, 0) * level * 0.12 + (level * 0.5) ** 2)
    x += sigma * (0.8 * _noise(rng, (h, w, 1), 0) + 0.6 * _noise(rng, (h, w, 3), grain))
    x = np.clip(x, 0, 1) ** (1 / 2.2)

    gray = x @ np.array([0.114, 0.587, 0.299], np.float32)
    saturation = rng.uniform(0.9, 1.35) if action else rng.uniform(0.7, 1.25)
    x = gray[..., None] + (x - gray[..., None]) * saturation
    if action:
        local = rng.uniform(0.08, 0.30)
        x += local * (gray - cv2.GaussianBlur(gray, (0, 0), 14 * px))[..., None]
        sharp = rng.uniform(0.7, 1.9)
    else:
        sharp = rng.uniform(0.0, 0.9)
    luma = cv2.GaussianBlur(x @ np.array([0.114, 0.587, 0.299], np.float32), (0, 0), 0.4)
    x += sharp * np.clip(luma - cv2.GaussianBlur(luma, (0, 0), 1.0 * px), -0.12, 0.12)[..., None]

    out = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    quality = rng.uniform(62, 95) if action else rng.uniform(35, 92)
    out = _jpeg(out, quality)
    look |= {"stops": stops, "warm": float(warm), "soft": float(soft), "noise": float(level), "saturation": float(saturation), "sharp": float(sharp), "jpeg": float(quality)}
    return out, look
