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
from .colormaps import (
    COLORMAP_LABELS,
    COLORMAPS,
    get_colormap,
    interpolate_lut,
    sample_colormap,
)
from .beat_fireworks import BeatFireworksEffect
from .beat_ripples import BeatRipplesEffect
from .env_monitor import EnvMonitorEffect
from .mirror_bars import MirrorBarsEffect
from .now_playing import NowPlayingEffect
from .oscilloscope import OscilloscopeEffect
from .peak_bars import PeakBarsEffect
from .synthwave_horizon import SynthwaveHorizonEffect
from .transition import EffectTransition
from .waterfall import WaterfallEffect

__all__ = [
    "COLORMAPS",
    "COLORMAP_LABELS",
    "EFFECT_REGISTRY",
    "FRAME_HEIGHT",
    "FRAME_SHAPE",
    "FRAME_WIDTH",
    "BeatFireworksEffect",
    "BeatRipplesEffect",
    "Effect",
    "EffectContext",
    "EffectRegistry",
    "EffectTransition",
    "EnvMonitorEffect",
    "MirrorBarsEffect",
    "NowPlayingEffect",
    "OscilloscopeEffect",
    "PeakBarsEffect",
    "SynthwaveHorizonEffect",
    "WaterfallEffect",
    "get_colormap",
    "interpolate_lut",
    "register_effect",
    "sample_colormap",
]
