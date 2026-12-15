"""Environment monitor effect displaying digital clock and AHT20 temperature/humidity."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Final

import numpy as np

from .base import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    Effect,
    EffectContext,
    register_effect,
)
from .colormaps import COLORMAPS, get_colormap

# Crisp 6x11 monospace digits for HH:MM clock (top row)
_DIGITS_6X11: Final[dict[str, tuple[str, ...]]] = {
    "0": (
        "011110",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "011110",
    ),
    "1": (
        "001100",
        "011100",
        "111100",
        "001100",
        "001100",
        "001100",
        "001100",
        "001100",
        "001100",
        "001100",
        "111111",
    ),
    "2": (
        "011110",
        "110011",
        "000011",
        "000011",
        "000110",
        "001100",
        "011000",
        "110000",
        "110000",
        "110011",
        "111111",
    ),
    "3": (
        "011110",
        "110011",
        "000011",
        "000011",
        "001110",
        "001110",
        "000011",
        "000011",
        "000011",
        "110011",
        "011110",
    ),
    "4": (
        "000110",
        "001110",
        "011110",
        "110110",
        "110110",
        "110110",
        "111111",
        "000110",
        "000110",
        "000110",
        "000110",
    ),
    "5": (
        "111111",
        "110000",
        "110000",
        "110000",
        "111110",
        "000011",
        "000011",
        "000011",
        "000011",
        "110011",
        "011110",
    ),
    "6": (
        "011110",
        "110011",
        "110000",
        "110000",
        "111110",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "011110",
    ),
    "7": (
        "111111",
        "110011",
        "000011",
        "000011",
        "000110",
        "000110",
        "001100",
        "001100",
        "001100",
        "001100",
        "001100",
    ),
    "8": (
        "011110",
        "110011",
        "110011",
        "110011",
        "011110",
        "011110",
        "110011",
        "110011",
        "110011",
        "110011",
        "011110",
    ),
    "9": (
        "011110",
        "110011",
        "110011",
        "110011",
        "110011",
        "011111",
        "000011",
        "000011",
        "000011",
        "110011",
        "011110",
    ),
}

# Compact 3x5 digits for seconds (SS)
_DIGITS_3X5: Final[dict[str, tuple[str, ...]]] = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "001", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
}

# Crisp 4x7 / variable-width glyphs for temperature & humidity (bottom row)
_SMALL_GLYPHS_7H: Final[dict[str, tuple[str, ...]]] = {
    "0": ("0110", "1001", "1001", "1001", "1001", "1001", "0110"),
    "1": ("0100", "1100", "0100", "0100", "0100", "0100", "1110"),
    "2": ("0110", "1001", "0001", "0010", "0100", "1000", "1111"),
    "3": ("1110", "0001", "0001", "0110", "0001", "0001", "1110"),
    "4": ("0010", "0110", "1010", "1010", "1111", "0010", "0010"),
    "5": ("1111", "1000", "1000", "1110", "0001", "0001", "1110"),
    "6": ("0110", "1000", "1000", "1110", "1001", "1001", "0110"),
    "7": ("1111", "0001", "0010", "0010", "0100", "0100", "0100"),
    "8": ("0110", "1001", "1001", "0110", "1001", "1001", "0110"),
    "9": ("0110", "1001", "1001", "0111", "0001", "0001", "0110"),
    "-": ("000", "000", "000", "111", "000", "000", "000"),
    ".": ("0", "0", "0", "0", "0", "1", "1"),
    "°": ("010", "101", "010", "000", "000", "000", "000"),
    "C": ("0111", "1000", "1000", "1000", "1000", "1000", "0111"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    " ": ("00", "00", "00", "00", "00", "00", "00"),
}


def _glyph_to_mask(glyph: tuple[str, ...]) -> np.ndarray:
    return np.array([[ch == "1" for ch in row] for row in glyph], dtype=bool)


def _draw_mask_with_halo(
    frame: np.ndarray,
    text_mask: np.ndarray,
    color_layer: np.ndarray,
) -> None:
    """Apply a 1px dark halo around text_mask over background, then blit color_layer."""
    padded = np.pad(text_mask, 1, mode="constant", constant_values=False)
    dilated = np.zeros_like(text_mask)
    for dy in range(3):
        for dx in range(3):
            dilated |= padded[dy : dy + FRAME_HEIGHT, dx : dx + FRAME_WIDTH]
    halo = dilated & (~text_mask)
    if np.any(halo):
        frame[halo] = (frame[halo].astype(np.float32) * 0.15).astype(np.uint8)
    if np.any(text_mask):
        frame[text_mask] = color_layer[text_mask]


@register_effect
class EnvMonitorEffect(Effect):
    """Digital clock + AHT20 temperature/humidity monitor over subtle spectrum."""

    effect_id = "env_monitor"
    display_name = "Env Monitor"
    supported_colormaps = tuple(COLORMAPS.keys())

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or datetime.now

    def reset(self) -> None:
        """Stateless effect; nothing to clear."""

    def _draw_background_spectrum(
        self, frame: np.ndarray, ctx: EffectContext, lut: np.ndarray
    ) -> None:
        spectrum = np.asarray(ctx.spectrum, dtype=np.float32).reshape(-1)
        if spectrum.size == 0 or float(ctx.gain) <= 0.0:
            return
        if spectrum.size == FRAME_WIDTH:
            cols = spectrum
        else:
            x_old = np.linspace(0.0, 1.0, spectrum.size, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, FRAME_WIDTH, dtype=np.float32)
            cols = np.interp(x_new, x_old, spectrum).astype(np.float32)

        levels = np.clip(cols * max(0.0, float(ctx.gain)), 0.0, 1.0)
        max_h = 16
        bar_heights = np.rint(levels * max_h).astype(np.int32)
        if int(np.max(bar_heights)) <= 0:
            return

        for x in range(FRAME_WIDTH):
            bh = int(bar_heights[x])
            if bh <= 0:
                continue
            y0 = FRAME_HEIGHT - bh
            for y in range(y0, FRAME_HEIGHT):
                lut_idx = min(
                    len(lut) - 1,
                    int((FRAME_HEIGHT - 1 - y) * (len(lut) - 1) / max(1, max_h - 1)),
                )
                frame[y, x, :] = (lut[lut_idx].astype(np.float32) * 0.16).astype(np.uint8)

    @staticmethod
    def _blit_glyph(
        text_mask: np.ndarray,
        color_layer: np.ndarray,
        glyph: tuple[str, ...],
        x0: int,
        y0: int,
        color: tuple[int, int, int],
    ) -> int:
        g_mask = _glyph_to_mask(glyph)
        gh, gw = g_mask.shape
        x1 = min(FRAME_WIDTH, x0 + gw)
        y1 = min(FRAME_HEIGHT, y0 + gh)
        if x1 > x0 and y1 > y0 and x0 >= 0 and y0 >= 0:
            sub = g_mask[: y1 - y0, : x1 - x0]
            text_mask[y0:y1, x0:x1] |= sub
            rgb = np.array(color, dtype=np.uint8)
            color_layer[y0:y1, x0:x1][sub] = rgb
        return gw

    def _measure_small_text(self, text: str) -> int:
        widths = [len(_SMALL_GLYPHS_7H[ch][0]) for ch in text if ch in _SMALL_GLYPHS_7H]
        if not widths:
            return 0
        return sum(widths) + max(0, len(widths) - 1)

    def _draw_small_text(
        self,
        text_mask: np.ndarray,
        color_layer: np.ndarray,
        text: str,
        x_start: int,
        y_top: int,
        color: tuple[int, int, int],
    ) -> int:
        x = x_start
        for ch in text:
            glyph = _SMALL_GLYPHS_7H.get(ch)
            if glyph is None:
                continue
            gw = self._blit_glyph(text_mask, color_layer, glyph, x, y_top, color)
            x += gw + 1
        return x

    def render(self, ctx: EffectContext) -> np.ndarray:
        lut, peak_color = get_colormap(ctx.colormap)
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        self._draw_background_spectrum(frame, ctx, lut)

        now = self._clock()
        hhmm = f"{now.hour:02d}{now.minute:02d}"
        sec_str = f"{now.second:02d}"

        text_mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=bool)
        color_layer = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

        # Colors derived from active colormap
        sec_c = lut[int(len(lut) * 0.65)]
        sec_color = (int(sec_c[0]), int(sec_c[1]), int(sec_c[2]))
        temp_c = lut[int(len(lut) * 0.85)]
        temp_color = (int(temp_c[0]), int(temp_c[1]), int(temp_c[2]))
        hum_c = lut[int(len(lut) * 0.30)]
        hum_color = (int(hum_c[0]), int(hum_c[1]), int(hum_c[2]))
        muted_color = (
            max(40, int(sec_color[0] * 0.45)),
            max(40, int(sec_color[1] * 0.45)),
            max(40, int(sec_color[2] * 0.45)),
        )

        # Top row: HH:MM (6x11 digits) + SS (3x5 digits), centered horizontally
        # Total width: 6+1+6 + 4(colon) + 6+1+6 + 3(gap) + 3+1+3 = 40px -> x0 = 12
        x = 12
        y_clock = 2
        for idx, ch in enumerate(hhmm):
            gw = self._blit_glyph(
                text_mask, color_layer, _DIGITS_6X11[ch], x, y_clock, peak_color
            )
            x += gw
            if idx == 1:
                colon_scale = 1.0 if (now.second % 2 == 0) else 0.40
                colon_rgb = (
                    int(peak_color[0] * colon_scale),
                    int(peak_color[1] * colon_scale),
                    int(peak_color[2] * colon_scale),
                )
                cx = x + 1
                for cy in (y_clock + 3, y_clock + 4, y_clock + 7, y_clock + 8):
                    text_mask[cy, cx : cx + 2] = True
                    color_layer[cy, cx : cx + 2] = colon_rgb
                x += 4
            elif idx in (0, 2):
                x += 1

        # Seconds (3x5) aligned near bottom-right of HH:MM
        sx = x + 3
        sy = y_clock + 6
        for idx, ch in enumerate(sec_str):
            gw = self._blit_glyph(
                text_mask, color_layer, _DIGITS_3X5[ch], sx, sy, sec_color
            )
            sx += gw + (1 if idx == 0 else 0)

        # Middle subtle second-progress bar at y=15 (x=6..57, 52px wide)
        bar_x0 = 6
        bar_w = 52
        filled = max(1, int(round(((now.second + 1) / 60.0) * bar_w)))
        dim_bar = (
            max(16, int(sec_color[0] * 0.18)),
            max(16, int(sec_color[1] * 0.18)),
            max(16, int(sec_color[2] * 0.18)),
        )
        lit_bar = (
            max(32, int(sec_color[0] * 0.55)),
            max(32, int(sec_color[1] * 0.55)),
            max(32, int(sec_color[2] * 0.55)),
        )
        text_mask[15, bar_x0 : bar_x0 + bar_w] = True
        color_layer[15, bar_x0 : bar_x0 + bar_w] = dim_bar
        color_layer[15, bar_x0 : bar_x0 + filled] = lit_bar

        # Bottom row (y=19..25): Temperature & Humidity
        if ctx.temperature_c is not None and np.isfinite(ctx.temperature_c):
            temp_text = f"{ctx.temperature_c:.1f}°C"
            t_col = temp_color
        else:
            temp_text = "--.-°C"
            t_col = muted_color

        if ctx.humidity_pct is not None and np.isfinite(ctx.humidity_pct):
            hum_val = max(0, min(100, int(round(ctx.humidity_pct))))
            hum_text = f"{hum_val}%"
            h_col = hum_color
        else:
            hum_text = "--%"
            h_col = muted_color

        temp_w = self._measure_small_text(temp_text)
        hum_w = self._measure_small_text(hum_text)
        gap_w = 4
        total_env_w = temp_w + gap_w + hum_w
        env_x = max(1, (FRAME_WIDTH - total_env_w) // 2)
        y_env = 19

        self._draw_small_text(text_mask, color_layer, temp_text, env_x, y_env, t_col)
        self._draw_small_text(
            text_mask, color_layer, hum_text, env_x + temp_w + gap_w, y_env, h_col
        )

        _draw_mask_with_halo(frame, text_mask, color_layer)
        return frame


__all__ = ["EnvMonitorEffect"]
