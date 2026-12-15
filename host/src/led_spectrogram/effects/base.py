"""Plugin-style effect interface and registry for 64x32 RGB LED visualizations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Final

import numpy as np

from ..transport import MATRIX_HEIGHT, MATRIX_WIDTH

FRAME_HEIGHT: Final[int] = MATRIX_HEIGHT
FRAME_WIDTH: Final[int] = MATRIX_WIDTH
FRAME_SHAPE: Final[tuple[int, int, int]] = (MATRIX_HEIGHT, MATRIX_WIDTH, 3)


@dataclass(frozen=True)
class EffectContext:
    """Per-frame inputs passed to an Effect implementation."""

    spectrum: np.ndarray
    dt: float = 1.0 / 30.0
    gain: float = 1.0
    colormap: str = "neon"
    waveform: np.ndarray | None = None
    timestamp: float = 0.0
    media_title: str = ""
    media_artist: str = ""
    media_playing: bool = False
    scroll_speed: float = 18.0
    temperature_c: float | None = None
    humidity_pct: float | None = None


class Effect(ABC):
    """Base class for all LED matrix visualization effects."""

    effect_id: str = ""
    display_name: str = ""
    supported_colormaps: tuple[str, ...] = ("neon",)

    @abstractmethod
    def render(self, ctx: EffectContext) -> np.ndarray:
        """Render a single (32, 64, 3) uint8 RGB frame."""

    def reset(self) -> None:
        """Reset any stateful animation memory (peaks, history buffers, etc.)."""


class EffectRegistry:
    """Registry allowing new visualization effects to be plugged in cleanly."""

    def __init__(self) -> None:
        self._registry: dict[str, type[Effect]] = {}

    def register(self, effect_cls: type[Effect]) -> type[Effect]:
        if not effect_cls.effect_id:
            raise ValueError(f"{effect_cls.__name__} must define a non-empty effect_id")
        self._registry[effect_cls.effect_id] = effect_cls
        return effect_cls

    def create(self, effect_id: str, **kwargs: object) -> Effect:
        if effect_id not in self._registry:
            available = ", ".join(sorted(self._registry))
            raise KeyError(f"Unknown effect '{effect_id}'. Available: {available}")
        return self._registry[effect_id](**kwargs)

    def get_class(self, effect_id: str) -> type[Effect]:
        return self._registry[effect_id]

    def list_effects(self) -> list[tuple[str, str]]:
        return [
            (eid, cls.display_name or eid) for eid, cls in self._registry.items()
        ]

    def __contains__(self, effect_id: str) -> bool:
        return effect_id in self._registry


EFFECT_REGISTRY = EffectRegistry()


def register_effect(effect_cls: type[Effect]) -> type[Effect]:
    """Decorator to register an Effect subclass into the global EFFECT_REGISTRY."""
    return EFFECT_REGISTRY.register(effect_cls)
