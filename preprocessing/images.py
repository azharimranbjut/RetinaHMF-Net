"""Image-level preprocessing shared by every dataset.

Besides cropping and resizing it removes acquisition marks that carry no anatomy but do
follow the diagnosis in public datasets: burned-in text and camera notches around the
fundus, and the black level of an OCT export. preprocessing/audit_shortcuts.py measures
how well such marks predict the labels before and after this step. Wide-field photographs
are cropped to the scale of ordinary ones, the only scale that the encoder learns.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

FUNDUS_SIZE = 384   # stored size; training crops to data.fundus_size
OCT_SIZE = 256
# Part of the width of a wide-field photograph that shows the retina at the scale of an ordinary one. Optic disc
# and fovea are 0.162 image widths apart in the wide-field photographs of the paired set (median of 38 healthy
# eyes) and 0.369 and 0.364 in the training photographs of DDR and IDRiD (48 healthy eyes each).
WIDE_FIELD_SHARE = 0.44


def read_image(path: str | Path, gray: bool = False) -> np.ndarray:
    """cv2.imread cannot open non-ASCII paths on Windows, so decode from bytes."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode {path}")
    return image if gray else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop_field_of_view(image: np.ndarray) -> np.ndarray:
    """Remove the black surround of a fundus photograph."""
    gray = image.max(2)
    threshold = max(12, 0.08 * float(np.percentile(gray, 95)))
    mask = cv2.medianBlur((gray > threshold).astype(np.uint8), 5)
    rows, cols = np.flatnonzero(mask.mean(1) > 0.02), np.flatnonzero(mask.mean(0) > 0.02)
    if len(rows) < 0.2 * image.shape[0] or len(cols) < 0.2 * image.shape[1]:
        return image  # nearly black photograph: keep it and let the quality head judge it
    return image[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def pad_to_square(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    border = [(top, side - h - top), (left, side - w - left)] + [(0, 0)] * (image.ndim - 2)
    return np.pad(image, border)


def resize(image: np.ndarray, size: int) -> np.ndarray:
    shrink = max(image.shape[:2]) > size
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def keep_circle(image: np.ndarray, radius: float = 0.97) -> np.ndarray:
    """Blacken everything outside the camera aperture: notches, text and coloured rims."""
    side = image.shape[0]
    offset = (np.arange(side) + 0.5) / side * 2 - 1
    return image * (offset[:, None] ** 2 + offset[None] ** 2 <= radius**2)[..., None].astype(np.uint8)


def central_field(image: np.ndarray, share: float = WIDE_FIELD_SHARE) -> np.ndarray:
    side = image.shape[0]
    size = round(share * side)
    first = (side - size) // 2
    return image[first : first + size, first : first + size]


def prepare_fundus(image: np.ndarray, wide: bool = False, size: int = FUNDUS_SIZE) -> np.ndarray:
    """``wide`` keeps only the central field, for wide-field photographs."""
    square = pad_to_square(crop_field_of_view(image))
    return keep_circle(resize(central_field(square) if wide else square, size))


def blank_white_padding(image: np.ndarray) -> np.ndarray:
    """Motion-corrected B-scans are padded with pure white; replace it with background."""
    white = (image >= 253).astype(np.uint8)
    if not (white[0].any() or white[-1].any() or white[:, 0].any() or white[:, -1].any()):
        return image
    _, components, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    h, w = image.shape
    share = stats[:, cv2.CC_STAT_AREA] / (h * w)
    upright = stats[:, cv2.CC_STAT_HEIGHT] > 2 * stats[:, cv2.CC_STAT_WIDTH]
    # Padding is a wedge at the upper or lower border or an upright strip at the sides. A saturated
    # retinal layer that leaves the image sideways is flat, so flat white there has to be large to count.
    # One paired scan (patient 1992, right eye) still loses two parts of such a layer, 0.3 % and 0.6 % of the image.
    padding = {c for c in np.unique(components[[0, -1]]) if c != 0 and share[c] > 0.0001}
    padding |= {c for c in np.unique(components[:, [0, -1]]) if c != 0 and share[c] > (0.0001 if upright[c] else 0.002)}
    if not padding:
        return image
    mask = np.isin(components, list(padding))
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0  # includes the JPEG ringing along the edge
    out = image.copy()
    out[mask] = np.percentile(image[~mask], 10) if (~mask).any() else 0
    return out


def common_black_level(image: np.ndarray) -> np.ndarray:
    """Map background noise to black and the brightest layers to white.

    About a third of a B-scan is vitreous or shadow, so the darkest 30 % of the pixels
    describe the background of this export.
    """
    dark = image[image <= np.percentile(image, 30)].astype(np.float32)
    black, white = dark.mean() + 2 * dark.std(), float(np.percentile(image, 99.5))
    if white - black < 10:
        return image  # blank or unreadable scan
    return (np.clip((image - black) / (white - black), 0, 1) * 255).astype(np.uint8)


def prepare_oct(image: np.ndarray, size: int = OCT_SIZE) -> np.ndarray:
    return common_black_level(resize(blank_white_padding(image), size))


def average_hash(image: np.ndarray, side: int = 16) -> str:
    """Compact perceptual fingerprint used to find duplicated images."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (side + 1, side), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
