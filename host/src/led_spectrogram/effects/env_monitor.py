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

# Crisp 6x14 2px-stroke bold digits for HH:MM clock (left column, y=9..22)
_DIGITS_6X14: Final[dict[str, tuple[str, ...]]] = {
    "0": (
        "011110",
        "111111",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "111111",
        "011110",
    ),
    "1": (
        "001100",
        "011100",
        "111100",
        "111100",
        "001100",
        "001100",
        "001100",
        "001100",
        "001100",
        "001100",
        "001100",
        "001100",
        "111111",
        "111111",
    ),
    "2": (
        "011110",
        "111111",
        "110011",
        "000011",
        "000011",
        "000111",
        "001110",
        "011100",
        "111000",
        "110000",
        "110000",
        "110000",
        "111111",
        "111111",
    ),
    "3": (
        "011110",
        "111111",
        "110011",
        "000011",
        "000011",
        "000011",
        "001110",
        "001110",
        "000011",
        "000011",
        "000011",
        "110011",
        "111111",
        "011110",
    ),
    "4": (
        "000110",
        "001110",
        "011110",
        "110110",
        "110110",
        "110110",
        "110110",
        "110110",
        "111111",
        "111111",
        "000110",
        "000110",
        "000110",
        "000110",
    ),
    "5": (
        "111111",
        "111111",
        "110000",
        "110000",
        "110000",
        "111110",
        "111111",
        "000011",
        "000011",
        "000011",
        "000011",
        "110011",
        "111111",
        "011110",
    ),
    "6": (
        "011110",
        "111111",
        "110011",
        "110000",
        "110000",
        "111110",
        "111111",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "111111",
        "011110",
    ),
    "7": (
        "111111",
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
        "001100",
        "001100",
    ),
    "8": (
        "011110",
        "111111",
        "110011",
        "110011",
        "110011",
        "011110",
        "011110",
        "110011",
        "110011",
        "110011",
        "110011",
        "110011",
        "111111",
        "011110",
    ),
    "9": (
        "011110",
        "111111",
        "110011",
        "110011",
        "110011",
        "110011",
        "111111",
        "011111",
        "000011",
        "000011",
        "000011",
        "110011",
        "111111",
        "011110",
    ),
}

# Crisp 4x7 / variable-width glyphs for temperature & humidity (right column)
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

# Compact 3x7 glyphs for long temperature values (e.g. -12.5°C)
_COMPACT_GLYPHS_7H: Final[dict[str, tuple[str, ...]]] = {
    "0": ("111", "101", "101", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "010", "010", "111"),
    "2": ("111", "001", "001", "111", "100", "100", "111"),
    "3": ("111", "001", "001", "111", "001", "001", "111"),
    "4": ("101", "101", "101", "111", "001", "001", "001"),
    "5": ("111", "100", "100", "111", "001", "001", "111"),
    "6": ("111", "100", "100", "111", "101", "101", "111"),
    "7": ("111", "001", "001", "010", "010", "010", "010"),
    "8": ("111", "101", "101", "111", "101", "101", "111"),
    "9": ("111", "101", "101", "111", "001", "001", "111"),
    "-": ("00", "00", "00", "11", "00", "00", "00"),
    ".": ("0", "0", "0", "0", "0", "1", "1"),
    "°": ("11", "11", "00", "00", "00", "00", "00"),
    "C": ("011", "100", "100", "100", "100", "100", "011"),
}

# 5x9 two-color thermometer icon: 'O' = outline, 'L' = red-orange liquid
_THERMOMETER_ICON: Final[tuple[str, ...]] = (
    ".OOO.",
    ".O.O.",
    ".OLO.",
    ".OLO.",
    ".OLO.",
    "OLLLO",
    "OLLLO",
    "OLLLO",
    ".OOO.",
)

# 5x8 two-color water drop icon: 'B' = vivid cyan-blue, 'W' = specular highlight
_DROP_ICON: Final[tuple[str, ...]] = (
    "..B..",
    "..B..",
    ".BBB.",
    ".BWB.",
    "BBWBB",
    "BBBBB",
    "BBBBB",
    ".BBB.",
)


def _glyph_to_mask(glyph: tuple[str, ...]) -> np.ndarray:
    return np.array([[ch == "1" for ch in row] for row in glyph], dtype=bool)


def _blend_rgb(
    base: tuple[int, int, int],
    tint: tuple[int, int, int],
    tint_weight: float,
) -> tuple[int, int, int]:
    w = max(0.0, min(1.0, tint_weight))
    inv = 1.0 - w
    return (
        int(round(base[0] * inv + tint[0] * w)),
        int(round(base[1] * inv + tint[1] * w)),
        int(round(base[2] * inv + tint[2] * w)),
    )


def _scale_rgb(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        max(0, min(255, int(round(rgb[0] * factor)))),
        max(0, min(255, int(round(rgb[1] * factor)))),
        max(0, min(255, int(round(rgb[2] * factor)))),
    )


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
        max_h = 18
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
                frame[y, x, :] = (lut[lut_idx].astype(np.float32) * 0.13).astype(np.uint8)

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
            color_layer[y0:y1, x0:x1][sub] = np.array(color, dtype=np.uint8)
        return gw

    @staticmethod
    def _blit_icon(
        text_mask: np.ndarray,
        color_layer: np.ndarray,
        icon: tuple[str, ...],
        x0: int,
        y0: int,
        palette: dict[str, tuple[int, int, int]],
    ) -> None:
        for dy, row in enumerate(icon):
            py = y0 + dy
            if not (0 <= py < FRAME_HEIGHT):
                continue
            for dx, ch in enumerate(row):
                px = x0 + dx
                if 0 <= px < FRAME_WIDTH and ch in palette:
                    text_mask[py, px] = True
                    color_layer[py, px] = palette[ch]

    @staticmethod
    def _measure_text(
        text: str, glyph_map: dict[str, tuple[str, ...]]
    ) -> int:
        widths = [len(glyph_map[ch][0]) for ch in text if ch in glyph_map]
        if not widths:
            return 0
        return sum(widths) + max(0, len(widths) - 1)

    def _draw_text(
        self,
        text_mask: np.ndarray,
        color_layer: np.ndarray,
        text: str,
        glyph_map: dict[str, tuple[str, ...]],
        x_start: int,
        y_top: int,
        color: tuple[int, int, int],
    ) -> int:
        x = x_start
        for ch in text:
            glyph = glyph_map.get(ch)
            if glyph is None:
                continue
            gw = self._blit_glyph(text_mask, color_layer, glyph, x, y_top, color)
            x += gw + 1
        return x

    @staticmethod
    def _draw_corner_brackets(
        text_mask: np.ndarray,
        color_layer: np.ndarray,
        accent_color: tuple[int, int, int],
    ) -> None:
        """Draw 3x3 L-brackets at the four corners with 1px inner margin."""
        rgb = np.array(accent_color, dtype=np.uint8)
        # Top-left (1,1), Top-right (60,1), Bottom-left (1,28), Bottom-right (60,28)
        coords = (
            # Top-left at (1, 1)
            (1, 1), (2, 1), (3, 1), (1, 2), (1, 3),
            # Top-right at (60, 1) -> spans x=60..62, y=1..3
            (60, 1), (61, 1), (62, 1), (62, 2), (62, 3),
            # Bottom-left at (1, 28) -> spans x=1..3, y=28..30
            (1, 28), (1, 29), (1, 30), (2, 30), (3, 30),
            # Bottom-right at (60, 28) -> spans x=60..62, y=28..30
            (62, 28), (62, 29), (60, 30), (61, 30), (62, 30),
        )
        for px, py in coords:
            text_mask[py, px] = True
            color_layer[py, px] = rgb

    def render(self, ctx: EffectContext) -> np.ndarray:
        lut, _peak_color = get_colormap(ctx.colormap)
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        self._draw_background_spectrum(frame, ctx, lut)

        now = self._clock()
        hhmm = f"{now.hour:02d}{now.minute:02d}"

        text_mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=bool)
        color_layer = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

        # Signature warm-amber / crisp-white / red-orange / cyan-blue palette
        # subtly tinted by the active colormap so all 7 colormaps are distinct.
        cmap_mid = lut[int(len(lut) * 0.55)]
        cmap_high = lut[int(len(lut) * 0.80)]
        cmap_tint = (int(cmap_high[0]), int(cmap_high[1]), int(cmap_high[2]))
        cmap_mid_rgb = (int(cmap_mid[0]), int(cmap_mid[1]), int(cmap_mid[2]))

        clock_color = _blend_rgb((255, 255, 255), cmap_tint, 0.08)
        accent_color = _blend_rgb((255, 185, 85), cmap_tint, 0.42)
        value_color = _blend_rgb((255, 222, 165), cmap_tint, 0.25)
        muted_color = _blend_rgb((115, 115, 122), cmap_mid_rgb, 0.20)

        thermo_outline = _blend_rgb((255, 180, 75), cmap_tint, 0.35)
        thermo_liquid = (255, 68, 22)
        drop_body = _blend_rgb((20, 185, 255), cmap_mid_rgb, 0.12)
        drop_highlight = (245, 252, 255)

        # Four-corner 3x3 L-brackets
        self._draw_corner_brackets(text_mask, color_layer, accent_color)

        # Left column (x=2..31, y=9..22): large bold HH:MM clock (6x14 digits)
        x = 2
        y_clock = 9
        for idx, ch in enumerate(hhmm):
            gw = self._blit_glyph(
                text_mask, color_layer, _DIGITS_6X14[ch], x, y_clock, clock_color
            )
            x += gw
            if idx == 1:
                colon_scale = 1.0 if (now.second % 2 == 0) else 0.32
                colon_rgb = _scale_rgb(accent_color, colon_scale)
                cx = x + 1
                for cy in (y_clock + 3, y_clock + 4, y_clock + 9, y_clock + 10):
                    text_mask[cy, cx : cx + 2] = True
                    color_layer[cy, cx : cx + 2] = colon_rgb
                x += 4  # 1px gap + 2px colon + 1px gap
            elif idx in (0, 2):
                x += 1

        # Right column (x=33..62): Top row Temperature (y=5..13)
        temp_ok = ctx.temperature_c is not None and bool(np.isfinite(ctx.temperature_c))
        if temp_ok:
            temp_text = f"{ctx.temperature_c:.1f}°C"
            t_col = value_color
            t_palette = {"O": thermo_outline, "L": thermo_liquid}
        else:
            temp_text = "--.-°C"
            t_col = muted_color
            t_palette = {
                "O": _scale_rgb(thermo_outline, 0.38),
                "L": _scale_rgb(thermo_liquid, 0.38),
            }

        self._blit_icon(text_mask, color_layer, _THERMOMETER_ICON, 33, 5, t_palette)

        temp_w = self._measure_text(temp_text, _SMALL_GLYPHS_7H)
        if temp_w <= 23:
            self._draw_text(
                text_mask, color_layer, temp_text, _SMALL_GLYPHS_7H, 39, 6, t_col
            )
        elif temp_w <= 25:
            self._draw_text(
                text_mask, color_layer, temp_text, _SMALL_GLYPHS_7H, 38, 6, t_col
            )
        else:
            self._draw_text(
                text_mask, color_layer, temp_text, _COMPACT_GLYPHS_7H, 39, 6, t_col
            )

        # Middle separator at y=16 (x=33..61, 29px wide): second / 59 progress bar
        bar_x0 = 33
        bar_w = 29
        filled = max(0, min(bar_w, int(round((now.second / 59.0) * bar_w))))
        dim_bar = _scale_rgb(muted_color, 0.45)
        lit_bar = accent_color
        text_mask[16, bar_x0 : bar_x0 + bar_w] = True
        color_layer[16, bar_x0 : bar_x0 + bar_w] = dim_bar
        if filled > 0:
            color_layer[16, bar_x0 : bar_x0 + filled] = lit_bar

        # Bottom row (y=19..26): Humidity icon + value
        hum_ok = ctx.humidity_pct is not None and bool(np.isfinite(ctx.humidity_pct))
        if hum_ok:
            hum_val = max(0, min(100, int(round(ctx.humidity_pct))))
            hum_text = f"{hum_val}%"
            h_col = value_color
            h_palette = {"B": drop_body, "W": drop_highlight}
        else:
            hum_text = "--%"
            h_col = muted_color
            h_palette = {
                "B": _scale_rgb(drop_body, 0.38),
                "W": _scale_rgb(drop_highlight, 0.38),
            }

        self._blit_icon(text_mask, color_layer, _DROP_ICON, 33, 19, h_palette)
        self._draw_text(
            text_mask, color_layer, hum_text, _SMALL_GLYPHS_7H, 40, 19, h_col
        )

        _draw_mask_with_halo(frame, text_mask, color_layer)
        return frame


__all__ = ["EnvMonitorEffect"]
