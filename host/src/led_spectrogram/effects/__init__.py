"""Visualization effects package (auto-registers built-in effects on import)."""

from .base import (
    EFFECT_REGISTRY,
    FRAME_HEIGHT,
    FRAME_SHAPE,
    FRAME_WIDTH,
    Effect,
    EffectContext,
    EffectRegistry,
    register_effect,
)
from .peak_bars import COLORMAP_LABELS, COLORMAPS, PeakBarsEffect

__all__ = [
    "COLORMAPS",
    "COLORMAP_LABELS",
    "EFFECT_REGISTRY",
    "FRAME_HEIGHT",
    "FRAME_SHAPE",
    "FRAME_WIDTH",
    "Effect",
    "EffectContext",
    "EffectRegistry",
    "PeakBarsEffect",
    "register_effect",
]
