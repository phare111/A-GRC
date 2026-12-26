"""Visual-token budget accounting for dynamic and fixed-cost VLM preprocessors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple


@dataclass(frozen=True)
class VisionBudgetConfig:
    """Vision tokenizer geometry for exact visual-token accounting.

    Defaults match Qwen3-VL / Qwen3.5-VL smart_resize (patch_size=16, merge_size=2 -> factor=32).
    Set `fixed_tokens` (e.g., 1 for uniform per-call accounting) to assign a constant cost per call.
    """

    factor: int = 32
    min_pixels: int = 4 * 32 * 32
    max_pixels: int = 16384 * 32 * 32
    fixed_tokens: Optional[int] = None


def smart_resize(
    width: int,
    height: int,
    cfg: VisionBudgetConfig = VisionBudgetConfig(),
) -> Tuple[int, int]:
    """Compute grid-aligned (W', H') divisible by cfg.factor."""
    f = cfg.factor
    h_bar = max(f, round(height / f) * f)
    w_bar = max(f, round(width / f) * f)
    if h_bar * w_bar > cfg.max_pixels:
        beta = math.sqrt((height * width) / cfg.max_pixels)
        h_bar = max(f, math.floor(height / beta / f) * f)
        w_bar = max(f, math.floor(width / beta / f) * f)
    elif h_bar * w_bar < cfg.min_pixels:
        beta = math.sqrt(cfg.min_pixels / (height * width))
        h_bar = math.ceil(height * beta / f) * f
        w_bar = math.ceil(width * beta / f) * f
    return int(w_bar), int(h_bar)


def count_visual_tokens(
    width: int,
    height: int,
    cfg: VisionBudgetConfig = VisionBudgetConfig(),
) -> int:
    """Return the visual-token (or uniform call) cost for an image of size (width, height)."""
    if cfg.fixed_tokens is not None:
        return int(cfg.fixed_tokens)
    w_bar, h_bar = smart_resize(width, height, cfg)
    return (w_bar // cfg.factor) * (h_bar // cfg.factor)


def compute_budget_limit(c0_tokens: int, budget_multiplier: float) -> int:
    """Compute total budget B = floor(budget_multiplier * C_0)."""
    return int(math.floor(c0_tokens * budget_multiplier + 1e-9))
