"""Minimal CLI demonstration of A-GRC on a single screenshot or offline mock scenarios."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageDraw

from agrc import (
    AGRCConfig,
    MockVLM,
    OpenAICompatibleVLM,
    VisionBudgetConfig,
    run_agrc,
)


_TARGET_RGB = (20, 148, 136)
_DISTRACTOR_RGB = (217, 119, 6)


def _make_synthetic_screenshot(
    target_point: Tuple[float, float],
    distractor_point: Optional[Tuple[float, float]] = None,
    size: Tuple[int, int] = (1920, 1080),
) -> Image.Image:
    """Generate a lightweight synthetic desktop canvas for the offline mock demo."""
    img = Image.new("RGB", size, (242, 245, 249))
    draw = ImageDraw.Draw(img)
    w, h = size
    # Top toolbar and left sidebar
    draw.rectangle((0, 0, w, 64), fill=(51, 65, 85))
    draw.rectangle((0, 64, 88, h), fill=(71, 85, 105))
    # Mock toolbar icons
    for i in range(6):
        x = 120 + i * 72
        draw.rounded_rectangle((x, 14, x + 44, 50), radius=6, fill=(148, 163, 184))
    for j in range(6):
        y = 110 + j * 72
        draw.rounded_rectangle((20, y, 68, y + 48), radius=6, fill=(148, 163, 184))

    def _draw_icon(pt: Tuple[float, float], color: Tuple[int, int, int]) -> None:
        cx, cy = int(round(pt[0] * w)), int(round(pt[1] * h))
        draw.rounded_rectangle((cx - 18, cy - 18, cx + 18, cy + 18), radius=5, fill=color)

    if distractor_point is not None:
        _draw_icon(distractor_point, _DISTRACTOR_RGB)
    _draw_icon(target_point, _TARGET_RGB)
    return img


def _save_visualization(image: Image.Image, point: Tuple[float, float], out_path: Path) -> None:
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    cx, cy = int(round(point[0] * w)), int(round(point[1] * h))
    r = max(12, int(round(0.014 * min(w, h))))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(183, 31, 73), width=3)
    draw.line((cx - r - 6, cy, cx + r + 6, cy), fill=(183, 31, 73), width=2)
    draw.line((cx, cy - r - 6, cx, cy + r + 6), fill=(183, 31, 73), width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path)


def _run_mock_demo() -> None:
    print("=== A-GRC Offline Mock Demo (1920x1080 synthetic screenshot) ===\n")

    # Case 1: Easy verified target -> 1-step MOVE early stopping
    easy_target = (0.25, 0.35)
    img_easy = _make_synthetic_screenshot(target_point=easy_target)
    easy_vlm = MockVLM(
        initial_point=easy_target,
        true_point=easy_target,
        escape_on_erase=False,
        target_rgb=_TARGET_RGB,
    )
    res_easy = run_agrc(img_easy, "Click the verified toolbar icon", easy_vlm)
    print("[Case 1: Verified Target -> Early Stop]")
    print(f"  Target     : ({easy_target[0]:.4f}, {easy_target[1]:.4f})")
    print(f"  Predicted  : ({res_easy.point[0]:.4f}, {res_easy.point[1]:.4f})")
    print(f"  Risk L*    : {res_easy.risk_score:.4f}")
    print(f"  Cost       : {res_easy.visual_tokens} tokens ({res_easy.token_ratio:.2f}x C0, {res_easy.num_calls} calls)")
    print(f"  Actions    : {res_easy.actions} -> {res_easy.stop_reason}\n")

    # Case 2: Misleading initial prior -> drift detected -> ERASE->MOVE recovery
    hard_prior = (0.20, 0.03)
    hard_target = (0.03, 0.30)
    img_hard = _make_synthetic_screenshot(target_point=hard_target, distractor_point=hard_prior)
    hard_vlm = MockVLM(
        initial_point=hard_prior,
        true_point=hard_target,
        escape_on_erase=True,
        target_rgb=_TARGET_RGB,
    )
    res_hard = run_agrc(img_hard, "Select the left-toolbar hand tool", hard_vlm)
    print("[Case 2: Misleading Prior -> Active Recovery]")
    print(f"  Target     : ({hard_target[0]:.4f}, {hard_target[1]:.4f})  [initial prior: ({hard_prior[0]:.2f}, {hard_prior[1]:.2f})]")
    print(f"  Predicted  : ({res_hard.point[0]:.4f}, {res_hard.point[1]:.4f})")
    print(f"  Risk L*    : {res_hard.risk_score:.4f}")
    print(f"  Cost       : {res_hard.visual_tokens} tokens ({res_hard.token_ratio:.2f}x C0, {res_hard.num_calls} calls)")
    print(f"  Actions    : {res_hard.actions} -> {res_hard.stop_reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A-GRC on a screenshot or offline mock demo.")
    parser.add_argument("--mock", action="store_true", help="Run the offline synthetic demo (no API key needed).")
    parser.add_argument("--image", type=Path, help="Path to an input GUI screenshot.")
    parser.add_argument("--instruction", type=str, help="Natural-language grounding instruction.")
    parser.add_argument("--model", type=str, default=None, help="VLM model name (or set AGRC_MODEL).")
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible base URL (or set AGRC_BASE_URL).")
    parser.add_argument("--lam", type=float, default=0.075, help="Lagrangian risk-budget trade-off parameter.")
    parser.add_argument("--budget", type=float, default=3.0, help="Visual budget multiplier (B = budget * C0).")
    parser.add_argument("--uniform-calls", action="store_true", help="Count cost as 1 unit per image call (e.g., B=5 calls).")
    parser.add_argument("--save-vis", type=Path, default=None, help="Optional output path to save a marked screenshot.")
    args = parser.parse_args()

    if args.mock:
        _run_mock_demo()
        return

    if not args.image or not args.instruction:
        parser.error("Provide --image and --instruction, or pass --mock for an offline demo.")

    image = Image.open(args.image).convert("RGB")
    vlm = OpenAICompatibleVLM(model=args.model, base_url=args.base_url)

    cfg = AGRCConfig(lam=args.lam, tau_override=0.028 if args.uniform_calls else None)
    bcfg = VisionBudgetConfig(fixed_tokens=1 if args.uniform_calls else None)
    res = run_agrc(image, args.instruction, vlm, budget_multiplier=args.budget, cfg=cfg, budget_cfg=bcfg)

    w, h = image.size
    px, py = int(round(res.point[0] * w)), int(round(res.point[1] * h))
    print(f"Normalized coordinate : ({res.point[0]:.4f}, {res.point[1]:.4f})")
    print(f"Pixel coordinate      : ({px}, {py}) on {w}x{h}")
    print(f"Ordinal risk L*       : {res.risk_score:.4f}")
    print(f"Cost                  : {res.visual_tokens} units ({res.token_ratio:.2f}x C0, {res.num_calls} calls)")
    print(f"Action trajectory     : {res.actions} ({res.stop_reason})")

    if args.save_vis is not None:
        _save_visualization(image, res.point, args.save_vis)
        print(f"Saved visualization   : {args.save_vis}")


if __name__ == "__main__":
    main()
