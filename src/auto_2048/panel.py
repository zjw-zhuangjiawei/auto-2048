"""Read the panel above the board: its labels and the score.

opencv finds the text lines — ink standing away from the panel's own most common
grey — and the readers only name them: tesseract for the digits, RapidOCR for
the Chinese labels, which tesseract cannot read in this font.  No screen size,
aspect ratio or theme colour appears here; the only reference is the board that
`grid` already located.
"""

import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from auto_2048.grid import Box, Cells

# Ink sits this far from the panel's background grey: the panel's boxes are 27
# levels away, their text 50-120.
INK = 60
# Components smaller than this are specks, not glyphs.
MIN_INK = 100
# Two components share a line when their heights overlap at least this much.
ROW_OVERLAP = 0.5
PADDING = 20
SCALE = 2
# tesseract's shapes for the digits it can confuse with letters in this font.
LOOKALIKE = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8"})
# The button labels this game uses; the score is found relative to them.
BUTTONS = ("撤回", "重置", "菜单")
# 撤回 scores 0.88 at best on this font.
OCR_CONFIDENCE = 0.6


@dataclass
class _Row:
    """Ink components that share a band of rows, and the band's extent."""

    top: int
    bottom: int
    boxes: list[Box]


@dataclass(frozen=True)
class Line:
    """A line of text the OCR found above the board."""

    text: str
    box: Box
    confidence: float


@lru_cache(maxsize=1)
def _engine() -> RapidOCR:
    return RapidOCR()


def lines(im: Image.Image, cells: Cells | None = None) -> list[Box]:
    """The text lines above the board: ink components sharing a row."""
    rows: list[_Row] = []
    for box, _ in sorted(_components(_panel(im, cells)), key=lambda part: part[0].y):
        for row in rows:
            shared = min(box.y + box.h, row.bottom) - max(box.y, row.top)
            if shared > ROW_OVERLAP * min(box.h, row.bottom - row.top):
                row.top = min(row.top, box.y)
                row.bottom = max(row.bottom, box.y + box.h)
                row.boxes.append(box)
                break
        else:
            rows.append(_Row(box.y, box.y + box.h, [box]))
    blended = []
    for row in rows:
        if row.bottom >= _panel(im, cells).shape[0] - 2:
            continue  # the cut at the board's edge, not a line of text
        left = min(part.x for part in row.boxes)
        right = max(part.x + part.w for part in row.boxes)
        blended.append(Box(left, row.top, right - left, row.bottom - row.top))
    return blended


def number(im: Image.Image, box: Box) -> int | None:
    """The digits in a text line, read with tesseract.

    The glyphs are fat, so they are thickened further before tesseract sees
    them; without that it reads 7292 as 1292 and a lone 0 as the letter O,
    which LOOKALIKE turns back into the digit.
    """
    page = _page(im, box)
    fat = cast(NDArray[np.uint8], cv2.dilate(page, np.ones((5, 5), np.uint8)))
    # tesseract trails punctuation after digits (`156)`), so keep the leading run.
    text = re.sub(r"[^0-9A-Za-z]+", "", _tesseract(fat).translate(LOOKALIKE))
    digits = re.match(r"\d+", text)
    return int(digits.group(0)) if digits else None


def buttons(im: Image.Image) -> list[Box]:
    """The labelled buttons above the board, left to right."""
    return sorted((line.box for line in labels(im) if line.text in BUTTONS), key=lambda box: box.x)


def score(im: Image.Image, cells: Cells | None = None) -> int | None:
    """The score: the number sharing the buttons' row band and left of them.

    The best-score box ends above that band, so it is never mistaken for the
    score however the two sizes differ.
    """
    row = buttons(im)
    if not row:
        return None
    top = min(box.y for box in row)
    left = min(box.x for box in row)
    for box in lines(im, cells):
        if box.x + box.w > left or box.y + box.h <= top:
            continue
        value = number(im, box)
        if value is not None:
            return value
    return None


def labels(im: Image.Image) -> list[Line]:
    """Every text line on the screen, named by RapidOCR."""
    found = _engine()(np.asarray(im.convert("RGB")))[0] or []
    out = []
    for corners, text, confidence in found:
        xs = [float(point[0]) for point in corners]
        ys = [float(point[1]) for point in corners]
        box = Box(int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys)))
        out.append(Line(text.replace(" ", ""), box, float(confidence)))
    return [line for line in out if line.confidence >= OCR_CONFIDENCE]


def label(im: Image.Image, *names: str) -> Box | None:
    """The box of the button labelled one of `names` (撤回, 重置, 菜单)."""
    for line in labels(im):
        if line.text in names:
            return line.box
    return None


def _panel(im: Image.Image, cells: Cells | None) -> NDArray[np.uint8]:
    """Grey rows down to the board's top edge."""
    gray = np.asarray(im.convert("L"))
    if cells is None:
        return gray
    return gray[: min(box.y for box in cells[0])]


def _components(gray: NDArray[np.uint8]) -> list[tuple[Box, int]]:
    """The ink components of a panel, i.e. what stands away from its background."""
    base = int(np.bincount(gray.ravel()).argmax())
    ink = (np.abs(gray.astype(int) - base) > INK).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    parts = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area > MIN_INK:
            parts.append((Box(x, y, w, h), area))
    return parts


def _page(im: Image.Image, box: Box) -> NDArray[np.uint8]:
    """A line rendered black on white, padded and scaled for a reader."""
    crop = np.asarray(im.convert("L").crop((box.x, box.y, box.x + box.w, box.y + box.h)))
    base = int(np.bincount(crop.ravel()).argmax())
    ink = (np.abs(crop.astype(int) - base) > INK).astype(np.uint8) * 255
    page = (255 - ink).astype(np.uint8)
    padded = cv2.copyMakeBorder(page, PADDING, PADDING, PADDING, PADDING, cv2.BORDER_CONSTANT, value=255)
    return cast(NDArray[np.uint8], cv2.resize(padded, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC))


def _tesseract(page: NDArray[np.uint8]) -> str:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        path = Path(handle.name)
    try:
        cv2.imwrite(str(path), page)
        result = subprocess.run(
            ["tesseract", str(path), "-", "--psm", "8"],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        path.unlink(missing_ok=True)
    return result.stdout.strip()
