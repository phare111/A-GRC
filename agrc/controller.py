"""Core A-GRC closed-loop controller: geometric risk scoring and global Lagrangian control."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, List, Optional, Tuple

from PIL import Image

from .budget import VisionBudgetConfig, compute_budget_limit, count_visual_tokens
from .interventions import (
    Box,
    Point,
    apply_erase,
    apply_move,
    build_compare_image,
    compute_offcenter_crop_box,
    map_point_from_crop,
)
from .vlm import BaseVLM, TargetStatus

FALLBACK_POINT: Point = (0.5, 0.5)


@dataclass
class AGRCConfig:
    """Default hyperparameters of A-GRC (frozen globally across benchmarks and backbones)."""

    move_scales: Tuple[float, ...] = (0.60, 0.45, 0.35)
    margin: float = 0.50
    tau_min: float = 0.014
    tau_max: float = 0.028
    tau_override: Optional[float] = None  # Set e.g. 0.028 under uniform per-call budgets
    rho_min: float = 0.025
    rho_gamma: float = 1.5
    erase_radius: float = 0.045
    explore_scale: float = 0.45
    sigma_0: float = 0.18
    sigma_min: float = 0.01
    eta: float = 0.34
    lam: float = 0.075
    max_steps: int = 5
    compare_scale: float = 0.24
    compare_alpha: float = 0.25
    compare_delta: float = 0.40


@dataclass
class HypothesisCluster:
    """Spatial hypothesis cluster H_i maintained in the hypothesis bank."""

    cluster_id: int
    rep_point: Point
    rep_scale: float = 1.0
    s_prev: float = 1.0
    sigma: float = 0.18
    move_violations: List[Tuple[float, float]] = field(default_factory=list)
    e_dep: float = 0.0
    erased: bool = False
    intact_count: int = 1
    intact_points: List[Tuple[Point, float]] = field(default_factory=list)
    erase_points: List[Point] = field(default_factory=list)
    move_dir_count: int = 0
    origin_source: str = "INITIAL"
    spawn_depth: int = 0

    def update_medoid(self, tau: float) -> None:
        """Update representative coordinate via fine-scale-weighted medoid (or median at >=3 zoomed views)."""
        if not self.intact_points:
            return
        if len(self.intact_points) == 1:
            self.rep_point, self.rep_scale = self.intact_points[0]
            return

        zoomed = [(pt, sc) for pt, sc in self.intact_points if sc < 0.999]
        if len(zoomed) >= 3:
            pts = [pt for pt, _ in zoomed] + list(self.erase_points)
            xs = sorted(pt[0] for pt in pts)
            ys = sorted(pt[1] for pt in pts)
            mid = len(xs) // 2
            mx = xs[mid] if len(xs) % 2 == 1 else 0.5 * (xs[mid - 1] + xs[mid])
            my = ys[mid] if len(ys) % 2 == 1 else 0.5 * (ys[mid - 1] + ys[mid])
            self.rep_point = (mx, my)
            self.rep_scale = min(sc for _, sc in zoomed)
            return

        pool = zoomed if len(zoomed) >= 2 else self.intact_points
        s2 = 2.0 * tau * tau
        best_pt, best_sc = pool[-1]
        best_score = -1.0
        for pt, sc in pool:
            sup = sum(math.exp(-(_euclid(pt, opt) ** 2) / s2) for opt, _ in pool)
            score = sup + 0.05 * (1.0 - sc)
            if score > best_score:
                best_score = score
                best_pt, best_sc = pt, sc
        self.rep_point = best_pt
        self.rep_scale = best_sc

    @property
    def e_inv(self) -> float:
        return min(v for v, _ in self.move_violations) if self.move_violations else 1.0

    @property
    def risk(self) -> float:
        """Non-compensatory Noisy-OR risk L(H_i) in [0, 1]."""
        return 1.0 - (1.0 - self.e_inv) * (1.0 - self.e_dep)


@dataclass
class AGRCResult:
    """Output returned by A-GRC for a single screenshot-instruction query."""

    point: Point
    risk_score: float
    visual_tokens: int
    c0_tokens: int
    budget_limit: int
    num_calls: int
    actions: List[str]
    stop_reason: str
    latency_sec: float

    @property
    def token_ratio(self) -> float:
        return self.visual_tokens / max(1, self.c0_tokens)


def _euclid(p1: Point, p2: Point) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _violation_move(dist: float, tau: float) -> float:
    return 1.0 - math.exp(-(dist * dist) / (2.0 * tau * tau))


def _violation_erase(status: TargetStatus, dist: Optional[float], radius: float) -> float:
    if status == TargetStatus.NOT_VISIBLE:
        return 0.0
    if dist is None:
        return 1.0
    return math.exp(-(dist * dist) / (2.0 * radius * radius))


def _retention_prob(scale: float, margin: float, sigma: float) -> float:
    r_cap = margin * scale
    return 1.0 - math.exp(-(r_cap * r_cap) / (2.0 * max(1e-6, sigma) ** 2))


def _crop_cost(
    image_size: Tuple[int, int],
    crop_box: Box,
    c0_tokens: int,
    budget_cfg: VisionBudgetConfig,
) -> Tuple[int, float]:
    w, h = image_size
    x0, y0, x1, y1 = crop_box
    cw = max(1, int(round((x1 - x0) * w)))
    ch = max(1, int(round((y1 - y0) * h)))
    tok = count_visual_tokens(cw, ch, budget_cfg)
    return tok, tok / max(1, c0_tokens)


class AGRCController:
    """Active Geometric Risk Control (A-GRC) inference controller."""

    def __init__(
        self,
        cfg: Optional[AGRCConfig] = None,
        budget_cfg: Optional[VisionBudgetConfig] = None,
    ) -> None:
        self.cfg = cfg or AGRCConfig()
        self.budget_cfg = budget_cfg or VisionBudgetConfig()

    def run(
        self,
        image: Image.Image,
        instruction: str,
        vlm: BaseVLM,
        budget_multiplier: float = 3.0,
    ) -> AGRCResult:
        """Execute closed-loop A-GRC grounding on a single screenshot."""
        t0 = time.perf_counter()
        cfg = self.cfg
        bcfg = self.budget_cfg
        img = image.convert("RGB")
        w, h = img.size

        c0_tokens = count_visual_tokens(w, h, bcfg)
        budget_limit = compute_budget_limit(c0_tokens, budget_multiplier)
        tau = (
            cfg.tau_override
            if cfg.tau_override is not None
            else max(cfg.tau_min, min(cfg.tau_max, 1.0 / max(1.0, math.sqrt(float(c0_tokens)))))
        )
        merge_tol = max(cfg.rho_min, cfg.rho_gamma * tau)

        # Step 0: Initial full-screen grounding with one-shot text-only format recovery
        status0, pt0, raw0 = vlm.ground(img, instruction, allow_not_visible=False)
        if status0 != TargetStatus.LOCATED or pt0 is None:
            status0, pt0, _ = vlm.recover_format(instruction, raw0)
        if status0 != TargetStatus.LOCATED or pt0 is None:
            pt0, origin0 = FALLBACK_POINT, "FALLBACK"
        else:
            origin0 = "INITIAL"

        clusters: List[HypothesisCluster] = [
            HypothesisCluster(
                cluster_id=0,
                rep_point=pt0,
                rep_scale=1.0,
                s_prev=1.0,
                sigma=cfg.sigma_0,
                intact_count=1,
                intact_points=[(pt0, 1.0)],
                origin_source=origin0,
            )
        ]

        total_tokens = c0_tokens
        num_calls = 1
        actions: List[str] = []
        stop_reason = "lagrangian_stop"

        def _find_or_create(
            point: Point,
            scale: float,
            source: str,
            is_intact: bool,
            spawn_depth: int = 0,
        ) -> HypothesisCluster:
            nearest: Optional[HypothesisCluster] = None
            best_d = 1e9
            for c in clusters:
                d = _euclid(c.rep_point, point)
                if d <= merge_tol and d < best_d:
                    best_d = d
                    nearest = c
            if nearest is not None:
                if is_intact:
                    nearest.intact_count += 1
                    nearest.intact_points.append((point, scale))
                else:
                    nearest.erase_points.append(point)
                nearest.update_medoid(tau)
                return nearest

            new_h = HypothesisCluster(
                cluster_id=len(clusters),
                rep_point=point,
                rep_scale=scale if is_intact else 1.0,
                s_prev=scale if (is_intact and spawn_depth > 0) else 1.0,
                sigma=cfg.sigma_0,
                intact_count=1 if is_intact else 0,
                intact_points=[(point, scale)] if is_intact else [],
                origin_source=source,
                spawn_depth=spawn_depth,
            )
            clusters.append(new_h)
            return new_h

        def _exec_move(target_h: HypothesisCluster, scale: float) -> None:
            nonlocal total_tokens, num_calls
            cbox = compute_offcenter_crop_box(
                anchor=target_h.rep_point,
                scale=scale,
                direction_idx=target_h.move_dir_count,
                margin=cfg.margin,
            )
            view_img, exact_box = apply_move(img, cbox)
            step_cost = count_visual_tokens(view_img.size[0], view_img.size[1], bcfg)
            if total_tokens + step_cost > budget_limit:
                return

            status, pt_view, _ = vlm.ground(view_img, instruction, allow_not_visible=False)
            total_tokens += step_cost
            num_calls += 1
            target_h.move_dir_count += 1
            target_h.s_prev = min(target_h.s_prev, scale)
            actions.append(f"MOVE_{scale:.2f}")

            if status == TargetStatus.LOCATED and pt_view is not None:
                pred_orig = map_point_from_crop(pt_view, exact_box)
                if target_h.intact_points:
                    d_t = min(_euclid(pred_orig, pt) for pt, _ in target_h.intact_points)
                else:
                    d_t = _euclid(pred_orig, target_h.rep_point)
                target_h.move_violations.append((_violation_move(d_t, tau), scale))
                target_h.sigma = max(d_t, cfg.sigma_min)

                if d_t <= merge_tol:
                    target_h.intact_count += 1
                    target_h.intact_points.append((pred_orig, scale))
                    target_h.update_medoid(tau)
                    return

                matched: Optional[HypothesisCluster] = None
                best_dm = 1e9
                for other in clusters:
                    if other.cluster_id == target_h.cluster_id:
                        continue
                    dm = _euclid(other.rep_point, pred_orig)
                    if dm <= merge_tol and dm < best_dm:
                        best_dm = dm
                        matched = other
                if matched is not None:
                    matched.move_violations.append((_violation_move(best_dm, tau), scale))
                    matched.intact_count += 1
                    matched.intact_points.append((pred_orig, scale))
                    matched.update_medoid(tau)
                    return

                _find_or_create(
                    pred_orig,
                    scale=scale,
                    source=f"MOVE_{scale:.2f}",
                    is_intact=True,
                    spawn_depth=target_h.spawn_depth + 1,
                )
            else:
                target_h.move_violations.append((1.0, scale))

        def _exec_explore(target_h: HypothesisCluster) -> None:
            nonlocal total_tokens, num_calls
            view_img, _ = apply_erase(img, target_h.rep_point, cfg.erase_radius)
            erase_cost = count_visual_tokens(view_img.size[0], view_img.size[1], bcfg)
            if total_tokens + erase_cost > budget_limit:
                return

            status, pt_view, _ = vlm.ground(view_img, instruction, allow_not_visible=True)
            total_tokens += erase_cost
            num_calls += 1
            target_h.erased = True
            actions.append("ERASE")

            dist = (
                _euclid(pt_view, target_h.rep_point)
                if (status == TargetStatus.LOCATED and pt_view is not None)
                else None
            )
            target_h.e_dep = max(target_h.e_dep, _violation_erase(status, dist, cfg.erase_radius))

            if status == TargetStatus.LOCATED and pt_view is not None and dist is not None and dist > cfg.erase_radius:
                new_h = _find_or_create(pt_view, scale=1.0, source="ERASE", is_intact=False)
                if not new_h.move_violations:
                    _exec_move(new_h, cfg.explore_scale)

        def _rank_clusters() -> List[HypothesisCluster]:
            return sorted(
                clusters,
                key=lambda c: (round(c.risk, 6), round(c.e_dep, 6), -c.intact_count, c.rep_scale),
            )

        def _select_rival(
            ranked: List[HypothesisCluster],
            lead: HypothesisCluster,
            drift_check: bool,
        ) -> Optional[HypothesisCluster]:
            if drift_check and _euclid(clusters[0].rep_point, lead.rep_point) > merge_tol:
                return clusters[0]
            return next(
                (
                    c
                    for c in ranked[1:]
                    if c.intact_count > 0 and _euclid(c.rep_point, lead.rep_point) > merge_tol
                ),
                None,
            )

        # Global Lagrangian risk-budget control loop
        for _ in range(cfg.max_steps):
            rem_tokens = budget_limit - total_tokens
            if rem_tokens <= 0:
                stop_reason = "budget_exhausted"
                break

            l_min = min(c.risk for c in clusters)
            best_action: Tuple[str, Optional[HypothesisCluster], Any] = ("STOP", None, None)
            best_gain = 0.0

            # 1. Evaluate MOVE(H_i, s)
            for h_i in clusters:
                for s in cfg.move_scales:
                    if s >= h_i.s_prev - 1e-6:
                        continue
                    cbox = compute_offcenter_crop_box(
                        h_i.rep_point, scale=s, direction_idx=h_i.move_dir_count, margin=cfg.margin
                    )
                    tok, c_ratio = _crop_cost((w, h), cbox, c0_tokens, bcfg)
                    if tok > rem_tokens:
                        continue
                    g_res = 1.0 if (not h_i.move_violations or h_i.s_prev >= 0.999) else max(0.0, 1.0 - s / h_i.s_prev)
                    p_in = _retention_prob(s, cfg.margin, h_i.sigma)
                    delta_local = h_i.e_inv * (1.0 - h_i.e_dep) * g_res * p_in
                    delta_global = max(0.0, delta_local - (h_i.risk - l_min))
                    net_gain = delta_global - cfg.lam * c_ratio
                    if net_gain > best_gain:
                        best_gain = net_gain
                        best_action = ("MOVE", h_i, s)
                    break

            # 2. Evaluate compound exploration ERASE(H_i) -> MOVE(H_new, s_exp)
            sample_box = compute_offcenter_crop_box((0.5, 0.5), scale=cfg.explore_scale, margin=cfg.margin)
            mv_tok, mv_ratio = _crop_cost((w, h), sample_box, c0_tokens, bcfg)
            if c0_tokens + mv_tok <= rem_tokens:
                unerased = [c for c in clusters if not c.erased]
                if unerased:
                    h_chal = clusters[0] if not clusters[0].erased else min(unerased, key=lambda c: c.risk)
                    net_gain = cfg.eta * l_min - cfg.lam * (1.0 + mv_ratio)
                    if net_gain > best_gain:
                        best_gain = net_gain
                        best_action = ("EXPLORE", h_chal, None)

            # 3. Evaluate terminal comparative adjudication COMPARE(H_a, H_b)
            if len(clusters) >= 2:
                ranked = _rank_clusters()
                lead = ranked[0]
                if lead.move_violations and (lead.s_prev <= cfg.explore_scale + 1e-6 or any(c.erased for c in clusters)):
                    drift = lead.spawn_depth >= 2 and lead.risk < 0.5
                    rival = _select_rival(ranked, lead, drift)
                    if rival is not None and not (rival.risk >= 0.99 and lead.risk < 0.90):
                        cmp_img = build_compare_image(img, lead.rep_point, rival.rep_point, cfg.compare_scale)
                        cmp_tok = count_visual_tokens(cmp_img.size[0], cmp_img.size[1], bcfg)
                        if cmp_tok <= rem_tokens:
                            cmp_ratio = cmp_tok / max(1, c0_tokens)
                            cmp_gain = cfg.compare_alpha * lead.risk * max(
                                0.0, 1.0 - (rival.risk - lead.risk) / cfg.compare_delta
                            )
                            net_gain = cmp_gain - cfg.lam * cmp_ratio
                            if net_gain > best_gain:
                                best_gain = net_gain
                                best_action = ("COMPARE", lead, (rival, cmp_img, cmp_tok))

            act_kind, act_h, act_arg = best_action
            if act_kind == "STOP" or act_h is None:
                stop_reason = "lagrangian_stop"
                break
            if act_kind == "COMPARE":
                rival, cmp_img, cmp_tok = act_arg
                choice, _ = vlm.compare_candidates(cmp_img, instruction)
                total_tokens += cmp_tok
                num_calls += 1
                actions.append("COMPARE")
                win_h = rival if choice == "B" else act_h
                risk_out = min(act_h.risk, win_h.risk)
                return AGRCResult(
                    point=win_h.rep_point,
                    risk_score=risk_out,
                    visual_tokens=total_tokens,
                    c0_tokens=c0_tokens,
                    budget_limit=budget_limit,
                    num_calls=num_calls,
                    actions=actions,
                    stop_reason="lagrangian_compare",
                    latency_sec=time.perf_counter() - t0,
                )
            if act_kind == "MOVE":
                _exec_move(act_h, act_arg)
            elif act_kind == "EXPLORE":
                _exec_explore(act_h)

        # Final delivery: select lowest-risk cluster with 2-hop drift check
        ranked = _rank_clusters()
        best_h = ranked[0]
        risk_score = best_h.risk
        need_drift_check = best_h.spawn_depth >= 2 and risk_score < 0.5
        rival_h = _select_rival(ranked, best_h, need_drift_check)
        if rival_h is not None:
            cmp_img = build_compare_image(img, best_h.rep_point, rival_h.rep_point, cfg.compare_scale)
            cmp_tok = count_visual_tokens(cmp_img.size[0], cmp_img.size[1], bcfg)
            cmp_ratio = cmp_tok / max(1, c0_tokens)
            cmp_gain = cfg.compare_alpha * risk_score * max(
                0.0, 1.0 - (rival_h.risk - risk_score) / cfg.compare_delta
            )
            rival_viable = not (rival_h.risk >= 0.99 and risk_score < 0.90)
            if total_tokens + cmp_tok <= budget_limit and (
                need_drift_check or (rival_viable and cmp_gain > cfg.lam * cmp_ratio)
            ):
                choice, _ = vlm.compare_candidates(cmp_img, instruction)
                total_tokens += cmp_tok
                num_calls += 1
                actions.append("COMPARE")
                if choice == "B":
                    best_h = rival_h
                    risk_score = min(risk_score, rival_h.risk)

        return AGRCResult(
            point=best_h.rep_point,
            risk_score=risk_score,
            visual_tokens=total_tokens,
            c0_tokens=c0_tokens,
            budget_limit=budget_limit,
            num_calls=num_calls,
            actions=actions,
            stop_reason=stop_reason,
            latency_sec=time.perf_counter() - t0,
        )


def run_agrc(
    image: Image.Image,
    instruction: str,
    vlm: BaseVLM,
    budget_multiplier: float = 3.0,
    cfg: Optional[AGRCConfig] = None,
    budget_cfg: Optional[VisionBudgetConfig] = None,
) -> AGRCResult:
    """Convenience wrapper to run A-GRC on a single image and instruction."""
    controller = AGRCController(cfg=cfg, budget_cfg=budget_cfg)
    return controller.run(image, instruction, vlm, budget_multiplier=budget_multiplier)
