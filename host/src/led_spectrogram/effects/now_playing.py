"""Now Playing visualization effect showing track title, artist, and mini spectrum."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np

from .base import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    Effect,
    EffectContext,
    register_effect,
)
from .colormaps import COLORMAPS, get_colormap

_BUNDLED_FONT_PATH: Final[Path] = (
    Path(__file__).resolve().parent.parent
    / "assets"
    / "fonts"
    / "KH-Dot-Kodenmachou-12-Ki.ttf"
)
_BUNDLED_FONT_FAMILY_CACHE: str | None = None
_SCROLL_SEPARATOR: Final[str] = "・"

# Full printable ASCII (0x20..0x7E) 5x7 fallback bitmap font for environments
# without an active QApplication.
_FONT_5X7: Final[dict[str, tuple[str, ...]]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    '"': ("01010", "01010", "01010", "00000", "00000", "00000", "00000"),
    "#": ("01010", "01010", "11111", "01010", "11111", "01010", "01010"),
    "$": ("00100", "01111", "10100", "01110", "00101", "11110", "00100"),
    "%": ("11000", "11001", "00010", "00100", "01000", "10011", "00011"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "'": ("00100", "00100", "01000", "00000", "00000", "00000", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "*": ("00000", "00100", "10101", "01110", "10101", "00100", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    ";": ("00000", "01100", "01100", "00000", "01100", "00100", "01000"),
    "<": ("00010", "00100", "01000", "10000", "01000", "00100", "00010"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    ">": ("01000", "00100", "00010", "00001", "00010", "00100", "01000"),
    "?": ("01110", "10001", "00001", "00110", "00100", "00000", "00100"),
    "@": ("01110", "10001", "10111", "10101", "10111", "10000", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "\\": ("10000", "01000", "01000", "00100", "00010", "00010", "00001"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    "^": ("00100", "01010", "10001", "00000", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "`": ("01000", "00100", "00010", "00000", "00000", "00000", "00000"),
    "a": ("00000", "00000", "01110", "00001", "01111", "10001", "01111"),
    "b": ("10000", "10000", "11110", "10001", "10001", "10001", "11110"),
    "c": ("00000", "00000", "01110", "10001", "10000", "10001", "01110"),
    "d": ("00001", "00001", "01111", "10001", "10001", "10001", "01111"),
    "e": ("00000", "00000", "01110", "10001", "11111", "10000", "01110"),
    "f": ("00110", "01001", "01000", "11100", "01000", "01000", "01000"),
    "g": ("00000", "00000", "01111", "10001", "01111", "00001", "01110"),
    "h": ("10000", "10000", "11110", "10001", "10001", "10001", "10001"),
    "i": ("00100", "00000", "01100", "00100", "00100", "00100", "01110"),
    "j": ("00010", "00000", "00110", "00010", "00010", "10010", "01100"),
    "k": ("10000", "10000", "10010", "10100", "11000", "10100", "10010"),
    "l": ("01100", "00100", "00100", "00100", "00100", "00100", "01110"),
    "m": ("00000", "00000", "11010", "10101", "10101", "10101", "10101"),
    "n": ("00000", "00000", "11110", "10001", "10001", "10001", "10001"),
    "o": ("00000", "00000", "01110", "10001", "10001", "10001", "01110"),
    "p": ("00000", "00000", "11110", "10001", "11110", "10000", "10000"),
    "q": ("00000", "00000", "01111", "10001", "01111", "00001", "00001"),
    "r": ("00000", "00000", "10110", "11001", "10000", "10000", "10000"),
    "s": ("00000", "00000", "01111", "10000", "01110", "00001", "11110"),
    "t": ("01000", "01000", "11100", "01000", "01000", "01001", "00110"),
    "u": ("00000", "00000", "10001", "10001", "10001", "10011", "01101"),
    "v": ("00000", "00000", "10001", "10001", "10001", "01010", "00100"),
    "w": ("00000", "00000", "10001", "10101", "10101", "10101", "01010"),
    "x": ("00000", "00000", "10001", "01010", "00100", "01010", "10001"),
    "y": ("00000", "00000", "10001", "10001", "01111", "00001", "01110"),
    "z": ("00000", "00000", "11111", "00010", "00100", "01000", "11111"),
    "{": ("00010", "00100", "00100", "01000", "00100", "00100", "00010"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "}": ("01000", "00100", "00100", "00010", "00100", "00100", "01000"),
    "~": ("00000", "01001", "10110", "00000", "00000", "00000", "00000"),
    "•": ("00000", "00000", "01110", "01110", "01110", "00000", "00000"),
    "・": ("00000", "00000", "00110", "00110", "00000", "00000", "00000"),
}

_MASK_CACHE: dict[tuple[str, int, bool, str], np.ndarray] = {}


def _get_bundled_font_family() -> str | None:
    """Register the bundled 12px pixel font with Qt when available and return its family."""
    global _BUNDLED_FONT_FAMILY_CACHE

    try:
        from PySide6.QtGui import QFontDatabase
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return None

    if QApplication.instance() is None:
        return None

    available_families = set(QFontDatabase.families())
    if _BUNDLED_FONT_FAMILY_CACHE and _BUNDLED_FONT_FAMILY_CACHE in available_families:
        return _BUNDLED_FONT_FAMILY_CACHE

    if not _BUNDLED_FONT_PATH.is_file():
        return None

    font_id = QFontDatabase.addApplicationFont(str(_BUNDLED_FONT_PATH))
    if font_id < 0:
        return None

    families = QFontDatabase.applicationFontFamilies(font_id)
    if not families:
        return None

    family = families[0]
    if family not in set(QFontDatabase.families()):
        return None

    _BUNDLED_FONT_FAMILY_CACHE = family
    return family


def _render_ascii_fallback(text: str, pixel_height: int) -> np.ndarray:
    chars = list(text)
    width = max(1, len(chars) * 6 - 1)
    mask = np.zeros((pixel_height, width), dtype=bool)
    y_offset = max(0, (pixel_height - 7) // 2)
    for idx, ch in enumerate(chars):
        glyph = _FONT_5X7.get(ch, _FONT_5X7["?"])
        x0 = idx * 6
        for gy, row_bits in enumerate(glyph):
            y = y_offset + gy
            if y >= pixel_height:
                break
            for gx, bit in enumerate(row_bits):
                if bit == "1":
                    mask[y, x0 + gx] = True
    return mask


def render_text_mask(text: str, pixel_height: int = 12) -> np.ndarray:
    """Rasterize text (including Japanese) into a (pixel_height, width) bool mask."""
    if not text:
        return np.zeros((pixel_height, 0), dtype=bool)

    qt_active = False
    try:
        from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter
        from PySide6.QtWidgets import QApplication

        qt_active = QApplication.instance() is not None
    except ImportError:
        qt_active = False

    bundled_family = _get_bundled_font_family() if qt_active else None
    cache_key = (text, pixel_height, qt_active, bundled_family or "")
    cached = _MASK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if not qt_active:
        mask = _render_ascii_fallback(text, pixel_height)
    else:
        use_bundled_pixel = bundled_family is not None and pixel_height >= 12
        if use_bundled_pixel:
            font = QFont(bundled_family)
            font.setPixelSize(12)
            font.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
            antialias = False
            threshold = 127
        else:
            font = QFont()
            font.setPixelSize(max(6, pixel_height - 1))
            antialias = True
            threshold = 96

        metrics = QFontMetrics(font)
        brect = metrics.boundingRect(text)
        x_pad = max(0, -brect.left())
        canvas_w = max(
            1, max(metrics.horizontalAdvance(text), brect.right() + 1) + x_pad
        )
        baseline_y = metrics.ascent() + max(
            0, (pixel_height - (metrics.ascent() + metrics.descent())) // 2
        )

        image = QImage(canvas_w, pixel_height, QImage.Format.Format_Grayscale8)
        image.fill(0)

        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, antialias)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, antialias)
        painter.setFont(font)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(x_pad, baseline_y, text)
        painter.end()

        bpl = image.bytesPerLine()
        buf = bytes(image.constBits())
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((pixel_height, bpl))
        mask = arr[:, :canvas_w] > threshold

    if len(_MASK_CACHE) >= 32:
        _MASK_CACHE.clear()
    _MASK_CACHE[cache_key] = mask
    return mask


@register_effect
class NowPlayingEffect(Effect):
    """Two-line scrolling track title & artist over a dimmed mini-spectrum."""

    effect_id = "now_playing"
    display_name = "Now Playing"
    supported_colormaps = tuple(COLORMAPS.keys())

    def __init__(
        self,
        scroll_speed: float = 18.0,
        initial_pause: float = 0.0,
    ) -> None:
        self._scroll_speed = max(4.0, float(scroll_speed))
        self._initial_pause = max(0.0, float(initial_pause))
        self._pause_elapsed = 0.0
        self._last_title = ""
        self._last_artist = ""
        self._title_offset = 0.0
        self._artist_offset = 0.0

    def reset(self) -> None:
        self._pause_elapsed = 0.0
        self._last_title = ""
        self._last_artist = ""
        self._title_offset = 0.0
        self._artist_offset = 0.0

    def _draw_background_spectrum(
        self, frame: np.ndarray, ctx: EffectContext, lut: np.ndarray
    ) -> None:
        spectrum = np.asarray(ctx.spectrum, dtype=np.float32).reshape(-1)
        if spectrum.size == 0:
            return
        if spectrum.size == FRAME_WIDTH:
            cols = spectrum
        else:
            x_old = np.linspace(0.0, 1.0, spectrum.size, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, FRAME_WIDTH, dtype=np.float32)
            cols = np.interp(x_new, x_old, spectrum).astype(np.float32)

        levels = np.clip(cols * max(0.0, float(ctx.gain)), 0.0, 1.0)
        max_h = 24
        for x in range(FRAME_WIDTH):
            bar_h = int(round(float(levels[x]) * max_h))
            if bar_h <= 0:
                continue
            y_start = FRAME_HEIGHT - bar_h
            for y in range(y_start, FRAME_HEIGHT):
                lut_idx = min(
                    len(lut) - 1,
                    int((FRAME_HEIGHT - 1 - y) * (len(lut) - 1) / max(1, max_h - 1)),
                )
                frame[y, x, :] = (lut[lut_idx].astype(np.float32) * 0.18).astype(
                    np.uint8
                )

    def _blit_text_line(
        self,
        frame: np.ndarray,
        text: str,
        y_top: int,
        color: tuple[int, int, int],
        offset: float,
        dt: float,
        scroll_speed: float,
    ) -> float:
        if not text:
            return 0.0

        mask = render_text_mask(text, pixel_height=12)
        text_w = mask.shape[1]
        if text_w == 0:
            return 0.0

        if text_w <= FRAME_WIDTH:
            window = np.zeros((mask.shape[0], FRAME_WIDTH), dtype=bool)
            x0 = (FRAME_WIDTH - text_w) // 2
            window[:, x0 : x0 + text_w] = mask
            next_offset = 0.0
        else:
            loop_mask = render_text_mask(
                f"{text}  {_SCROLL_SEPARATOR}  ", pixel_height=12
            )
            loop_w = loop_mask.shape[1]
            start = int(offset) % loop_w
            indices = (np.arange(FRAME_WIDTH) + start) % loop_w
            window = loop_mask[:, indices]
            next_offset = (offset + scroll_speed * max(0.0, float(dt))) % loop_w

        h = min(mask.shape[0], FRAME_HEIGHT - y_top)
        if h <= 0:
            return next_offset

        # 1px dark halo (3x3 dilation minus text) for legibility over spectrum bars
        text_mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=bool)
        text_mask[y_top : y_top + h, :] = window[:h, :]
        padded = np.pad(text_mask, 1, mode="constant", constant_values=False)
        dilated = np.zeros_like(text_mask)
        for dy in range(3):
            for dx in range(3):
                dilated |= padded[dy : dy + FRAME_HEIGHT, dx : dx + FRAME_WIDTH]
        halo = dilated & ~text_mask
        frame[halo] = (frame[halo].astype(np.float32) * 0.15).astype(np.uint8)
        frame[text_mask] = np.array(color, dtype=np.uint8)

        return next_offset

    def render(self, ctx: EffectContext) -> np.ndarray:
        lut, peak_color = get_colormap(ctx.colormap)
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        self._draw_background_spectrum(frame, ctx, lut)

        title = ctx.media_title.strip()
        artist = ctx.media_artist.strip()
        if not title and not artist:
            title = "NO TRACK"
            artist = "PLAY AUDIO"

        if title != self._last_title:
            self._last_title = title
            self._title_offset = 0.0
            self._pause_elapsed = 0.0
        if artist != self._last_artist:
            self._last_artist = artist
            self._artist_offset = 0.0
            self._pause_elapsed = 0.0

        dt_val = max(0.0, float(ctx.dt))
        if self._pause_elapsed < self._initial_pause:
            self._pause_elapsed += dt_val
            scroll_dt = 0.0
        else:
            scroll_dt = dt_val

        speed = max(4.0, float(getattr(ctx, "scroll_speed", self._scroll_speed)))
        accent = lut[int(len(lut) * 0.65)]
        artist_color = (int(accent[0]), int(accent[1]), int(accent[2]))

        self._title_offset = self._blit_text_line(
            frame,
            title,
            y_top=2,
            color=peak_color,
            offset=self._title_offset,
            dt=scroll_dt,
            scroll_speed=speed,
        )
        self._artist_offset = self._blit_text_line(
            frame,
            artist,
            y_top=17,
            color=artist_color,
            offset=self._artist_offset,
            dt=scroll_dt,
            scroll_speed=speed,
        )
        return frame


__all__ = ["NowPlayingEffect", "render_text_mask"]
