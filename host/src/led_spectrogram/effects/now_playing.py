"""Now Playing visualization effect showing track title, artist, and mini spectrum."""

from __future__ import annotations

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

# Minimal 5x7 fallback bitmap font for environments without an active QApplication
_FONT_5X7: Final[dict[str, tuple[str, ...]]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "•": ("00000", "00000", "01110", "01110", "01110", "00000", "00000"),
    "?": ("01110", "10001", "00001", "00110", "00100", "00000", "00100"),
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
}

_MASK_CACHE: dict[tuple[str, int, bool], np.ndarray] = {}


def _render_ascii_fallback(text: str, pixel_height: int) -> np.ndarray:
    chars = [ch.upper() for ch in text]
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


def render_text_mask(text: str, pixel_height: int = 10) -> np.ndarray:
    """Rasterize text (including Japanese) into a (pixel_height, width) bool mask."""
    if not text:
        return np.zeros((pixel_height, 0), dtype=bool)

    qt_active = False
    try:
        from PySide6.QtCore import QRect, Qt
        from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter
        from PySide6.QtWidgets import QApplication

        qt_active = QApplication.instance() is not None
    except ImportError:
        qt_active = False

    cache_key = (text, pixel_height, qt_active)
    cached = _MASK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if not qt_active:
        mask = _render_ascii_fallback(text, pixel_height)
    else:
        font = QFont()
        font.setPixelSize(max(6, pixel_height - 1))
        font.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
        metrics = QFontMetrics(font)
        text_width = max(1, metrics.horizontalAdvance(text) + 2)

        image = QImage(text_width, pixel_height, QImage.Format.Format_Grayscale8)
        image.fill(0)

        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, False)
        painter.setFont(font)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(
            QRect(0, 0, text_width, pixel_height),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            text,
        )
        painter.end()

        bpl = image.bytesPerLine()
        buf = bytes(image.constBits())
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((pixel_height, bpl))
        mask = arr[:, :text_width] > 127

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
                frame[y, x, :] = (lut[lut_idx].astype(np.float32) * 0.28).astype(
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

        mask = render_text_mask(text, pixel_height=10)
        text_w = mask.shape[1]
        if text_w == 0:
            return 0.0

        if text_w <= FRAME_WIDTH:
            window = np.zeros((mask.shape[0], FRAME_WIDTH), dtype=bool)
            x0 = (FRAME_WIDTH - text_w) // 2
            window[:, x0 : x0 + text_w] = mask
            next_offset = 0.0
        else:
            loop_mask = render_text_mask(f"{text}   •   ", pixel_height=10)
            loop_w = loop_mask.shape[1]
            start = int(offset) % loop_w
            indices = (np.arange(FRAME_WIDTH) + start) % loop_w
            window = loop_mask[:, indices]
            next_offset = (offset + scroll_speed * max(0.0, float(dt))) % loop_w

        h = min(mask.shape[0], FRAME_HEIGHT - y_top)
        if h <= 0:
            return next_offset

        # Subtle drop shadow (1px down-right) for legibility over spectrum bars
        for dy in range(h):
            sy = y_top + dy + 1
            if sy >= FRAME_HEIGHT:
                break
            shadow_cols = np.where(window[dy, : FRAME_WIDTH - 1])[0] + 1
            if shadow_cols.size > 0:
                frame[sy, shadow_cols, :] = (
                    frame[sy, shadow_cols, :].astype(np.float32) * 0.2
                ).astype(np.uint8)

        rgb = np.array(color, dtype=np.uint8)
        for dy in range(h):
            py = y_top + dy
            lit_cols = np.where(window[dy])[0]
            if lit_cols.size > 0:
                frame[py, lit_cols, :] = rgb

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
            y_top=15,
            color=artist_color,
            offset=self._artist_offset,
            dt=scroll_dt,
            scroll_speed=speed,
        )
        return frame


__all__ = ["NowPlayingEffect", "render_text_mask"]
