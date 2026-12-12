"""The board as pixels: locate the 4x4 grid and read what is in each cell.

The board is drawn as cells separated by uniform gaps of the board's background
color, and that same color forms a frame around the grid.  So the lattice shows
up as full-length runs of one color in the column and row projections: 4x4 cells
give exactly 5 runs per axis (frame, 3 inner gaps, frame).

Nothing here knows the game's palette: the gap color, each tile's color and each
value are taken from the frame.  The first time a tile color appears it is read
with OCR and cached, so later frames are a pure colour lookup.
"""

import logging
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import cast

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

from auto_2048.board import SIZE, Board

logger = logging.getLogger(__name__)

MIN_COLOR_PIXELS = 1000
# Tile colours are flat; the drop shadow is at least 20 levels darker.
TILE_TOLERANCE = 6
# A cell is empty when nothing in it stands out from its flat color.  Measured:
# empty 3-5 levels, digit 109-255, and a box that drifted a few pixels into the
# frame stays under 20.
TILE_MIN_DEV = 60
# OCR only needs to name a color once; anything else is rejected as a misread.
OCR_MIN_CONFIDENCE = 70.0
# Glyph heights tesseract is happy with, and how far from the cell color ink must be.
OCR_HEIGHTS = (40, 56)
OCR_INK = 0.7

PALETTE: dict[tuple[int, int, int], int] = {}


@dataclass(frozen=True)
class Box:
    """A rectangle in screen pixels, anchored at its top-left corner."""

    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[int, int]:
        """The pixel in the middle of the box."""
        return self.x + self.w // 2, self.y + self.h // 2

    def inset(self, fraction: float) -> Box:
        """Inner box, `fraction` of the size away from every edge."""
        dx, dy = round(self.w * fraction), round(self.h * fraction)
        return Box(self.x + dx, self.y + dy, self.w - 2 * dx, self.h - 2 * dy)

    def colors(self, im: Image.Image) -> list[tuple[int, tuple[int, int, int]]]:
        """(count, color) pairs of the box, most frequent first."""
        crop = im.crop((self.x, self.y, self.x + self.w, self.y + self.h))
        # `im` is RGB throughout the package, so the pairs are colours, not floats.
        found = cast("list[tuple[int, tuple[int, int, int]]] | None", crop.getcolors(1 << 16))
        if found is None:
            raise RuntimeError(f"a {self.w}x{self.h} cell has more than {1 << 16} colours")
        return sorted(found, reverse=True)

    def color(self, im: Image.Image) -> tuple[int, int, int]:
        """Most common colour in the box.

        The digits take 15-20% of a cell and the tile shadows up to 8%, but the
        flat tile color is always 80%+ and no corner of the cell is free of
        digits, so the mode of the whole cell is the only safe sample.
        """
        return self.colors(im)[0][1]

    def flatness(self, im: Image.Image) -> float:
        """Share of the box covered by its own most common colour."""
        return self.colors(im)[0][0] / (self.w * self.h)


Cells = tuple[tuple[Box, ...], ...]


def _mask(im: Image.Image, color: tuple[int, int, int], tol: int = 0) -> Image.Image:
    """White where the pixel is within `tol` of `color` on every channel."""
    near = [
        ImageChops.difference(ch, Image.new("L", ch.size, v)).point(lambda p: 255 if p <= tol else 0)
        for ch, v in zip(im.split(), color, strict=True)
    ]
    return ImageChops.multiply(ImageChops.multiply(near[0], near[1]), near[2])


def _coverage(im: Image.Image, color: tuple[int, int, int], axis: str) -> bytes:
    """Fraction of each column (axis='x') or row (axis='y') equal to `color`."""
    w, h = im.size
    mask = _mask(im, color).convert("L")
    return mask.resize((w, 1) if axis == "x" else (1, h), Image.Resampling.BOX).tobytes()


def _runs(profile: bytes, threshold: int) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, v in enumerate(profile):
        if v >= threshold and start is None:
            start = i
        elif v < threshold and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(profile) - 1))
    return runs


def _lattice(profile: bytes) -> list[tuple[int, int]]:
    # A gap line spans the grid, which is most of the board panel; half of the
    # longest same-color run excludes the thinner gaps around the header boxes.
    return _runs(profile, max(1, max(profile) // 2))


def _cells(runs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(start, size) per cell on one axis, on a uniform pitch.

    Tiles cast a shadow into the following gap, so the measured gaps are not all
    the same width; a uniform size from the widest gap keeps every cell the same,
    while each start follows its own gap.
    """
    pitch = (runs[-1][1] - runs[0][1] + 1) / SIZE
    gap = max(e - s + 1 for s, e in runs[1:-1])  # shadows narrow some gaps
    size = round(pitch) - gap
    return [(runs[i][1] + 1, size) for i in range(SIZE)]


def _tighten(im: Image.Image, box: Box, pad: int = 16) -> Box:
    """Shrink `box` onto the flat area of its own colour, so no shadow is in it."""
    color = box.color(im)
    window = Box(box.x - pad, box.y - pad, box.w + 2 * pad, box.h + 2 * pad)
    mask = _mask(im, color, TILE_TOLERANCE).crop((window.x, window.y, window.x + window.w, window.y + window.h))
    bbox = mask.getbbox()
    if bbox is None:
        return box
    return Box(window.x + bbox[0], window.y + bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1])


def find_cells(im: Image.Image) -> Cells:
    """Return the SIZE x SIZE cell boxes, row-major."""
    # The image is RGB, so every entry is a colour count, never a float.
    counted = cast("list[tuple[int, tuple[int, int, int]]] | None", im.getcolors(maxcolors=1 << 22)) or []
    colors = [(n, c) for n, c in counted if n >= MIN_COLOR_PIXELS]
    colors.sort(reverse=True)
    if len(colors) < 2:
        raise RuntimeError(f"no board on screen (only {len(colors)} dominant color)")

    for _, color in colors[1:]:  # skip the page background
        cols, rows = (
            _lattice(_coverage(im, color, "x")),
            _lattice(_coverage(im, color, "y")),
        )
        if len(cols) != SIZE + 1 or len(rows) != SIZE + 1:
            continue
        return tuple(tuple(_tighten(im, Box(x, y, size, h)) for x, size in _cells(cols)) for y, h in _cells(rows))

    raise RuntimeError(f"no {SIZE}x{SIZE} lattice found")


def annotate(
    im: Image.Image,
    cells: Cells,
    values: tuple[tuple[int, ...], ...] | None = None,
) -> Image.Image:
    """Copy of `im` with every cell outlined and labelled."""
    out = im.copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=max(12, cells[0][0].w // 6))
    for r, row in enumerate(cells):
        for c, b in enumerate(row):
            label = f"{r}{c}" if values is None else str(values[r][c] or "")
            draw.rectangle((b.x, b.y, b.x + b.w - 1, b.y + b.h - 1), outline="red", width=3)
            draw.text((b.x + 6, b.y + 4), label, fill="red", font=font)
    return out


def _distance(crop: Image.Image, color: tuple[int, int, int]) -> Image.Image:
    """How far each pixel of the cell is from the cell's own flat color.

    The glyph is the extreme; the drop shadow is a blend with the tile color and
    lands at about a quarter of that distance.
    """
    apart = [ImageChops.difference(ch, Image.new("L", ch.size, v)) for ch, v in zip(crop.split(), color, strict=True)]
    return ImageChops.lighter(ImageChops.lighter(apart[0], apart[1]), apart[2])


def _extreme(image: Image.Image) -> int:
    """The largest pixel value of an "L" image."""
    return cast(tuple[int, int], image.getextrema())[1]


def _cut(distance: Image.Image) -> int:
    return max(1, int(_extreme(distance) * OCR_INK))


def contrast(im: Image.Image, box: Box) -> int:
    """Strongest distance from the cell's own color: 3-5 empty, 109+ a digit."""
    crop = im.crop((box.x, box.y, box.x + box.w, box.y + box.h))
    return _extreme(_distance(crop, box.color(im)))


def ocr_value(im: Image.Image, box: Box) -> int | None:
    """Read the digit in a cell, with no knowledge of the game's colours.

    The glyph is whatever sits far from the cell's own flat color, so the drop
    shadow drops out.  It is cropped tight and scaled to a fixed height so 1-
    and 2-digit tiles are read the same way, then handed to tesseract.  A result
    is only accepted if it is a power of two and tesseract is confident.
    """
    crop = im.crop((box.x, box.y, box.x + box.w, box.y + box.h))
    distance = _distance(crop, box.color(im))
    glyph = ImageOps.invert(distance.point(lambda p: 0 if p >= _cut(distance) else 255))
    bbox = glyph.getbbox()
    if bbox is None:
        return None
    glyph = glyph.convert("L").crop(bbox)

    # One size is not enough: tesseract drops wide 2-digit glyphs at 56px.
    for height in OCR_HEIGHTS:
        page = Image.new("L", (round(glyph.width * height / glyph.height) + 40, height + 40), 0)
        page.paste(glyph.resize((page.width - 40, height), Image.Resampling.LANCZOS), (20, 20))
        value = _tesseract(ImageOps.invert(page))
        if value is not None:
            return value
    return None


def _tesseract(page: Image.Image) -> int | None:
    """Digit tesseract is confident about, if it is a power of two."""
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        page.save(f.name)
        result = subprocess.run(
            [
                "tesseract",
                f.name,
                "-",
                "--psm",
                "8",
                "-c",
                "tessedit_char_whitelist=0123456789",
                "tsv",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    for line in result.stdout.splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) < 12 or not fields[11].strip().isdigit():
            continue
        if float(fields[10] or 0) < OCR_MIN_CONFIDENCE:
            continue
        value = int(fields[11])
        if value >= 2 and value & (value - 1) == 0:
            return value
    return None


GRID: Cells | None = None
GRID_GAP: tuple[int, int, int] | None = None
# Empty cells are 99% one color and tiles 80%+, so anything this flat is a cell.
MIN_CELL_FLATNESS = 0.5


def read_board(im: Image.Image, cells: Cells | None = None) -> Board:
    """The board in `im`; a tile colour is calibrated with OCR the first time it shows.

    The grid is located once and reused: find_cells() is most of a 200ms frame
    and the board never moves.  A cached grid is only trusted while the screen shows the
    same gap colour and the boxes still land on flat cells, so a locked, rotated
    or replaced screen falls back to a full find_cells().
    """
    global GRID, GRID_GAP
    if cells is None:
        if GRID is not None and _still_on_board(im, GRID, GRID_GAP):
            cells = GRID
        else:
            GRID = cells = find_cells(im)
            GRID_GAP = cast("tuple[int, int, int]", im.getpixel(_gap_point(GRID)))

    started = time.perf_counter()
    values: list[list[int]] = []
    for row in cells:
        line: list[int] = []
        for box in row:
            color = box.color(im)
            if contrast(im, box) < TILE_MIN_DEV:
                line.append(0)
                continue
            if color not in PALETTE:
                value = ocr_value(im, box)
                if value is None:
                    raise RuntimeError(f"cannot read the tile of colour {color}")
                PALETTE[color] = value
                logger.info("tile colour %s reads %d", color, value)
            line.append(PALETTE[color])
        values.append(line)
    logger.debug("board read in %.0f ms", (time.perf_counter() - started) * 1000)
    return Board(values)


def _gap_point(cells: Cells) -> tuple[int, int]:
    """The pixel in the gap between the first two cells of the top row."""
    left, right = cells[0][0], cells[0][1]
    return (left.x + left.w + right.x) // 2, left.y + left.h // 2


def _still_on_board(
    im: Image.Image,
    cells: Cells,
    gap: tuple[int, int, int] | None,
) -> bool:
    return im.getpixel(_gap_point(cells)) == gap and all(
        box.flatness(im) >= MIN_CELL_FLATNESS for row in cells for box in row
    )
