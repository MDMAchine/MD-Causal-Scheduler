# ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
# █▓▒░                                                                     ░▒▓█
# █▓▒░        md_causal_scheduler_core.py — Core Math Engine v2.1.0        ░▒▓█
# █▓▒░                                                                     ░▒▓█
# ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Alexander Allan (MDMAchine) — A&E Concepts
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details: https://www.gnu.org/licenses/
# ╠════════════════════════════════════════════════════════════════════════════
# ║ CORE RESPONSIBILITIES:
# ║   • LINA Time Warping algorithms.
# ║   • 14 base schedule generators (stateless, pure PyTorch math).
# ║   • Split Schedule junction and flooring logic.
# ║   • No ComfyUI imports — can run standalone.
# ╚════════════════════════════════════════════════════════════════════════════

import torch
import math

CONST_EPSILON        = 1e-6
CONST_MONOTONIC_DECAY = 0.99

# ─────────────────────────────────────────────────────────────────────────────
# Base schedule generators
# All return a tensor of shape (steps + 1,): steps active sigmas + terminal 0.
# ─────────────────────────────────────────────────────────────────────────────

def _native_karras(steps, s_min, s_max, rho, device):
    ramp        = torch.linspace(0, 1, steps, device=device)
    min_inv_rho = s_min ** (1.0 / rho)
    max_inv_rho = s_max ** (1.0 / rho)
    sigmas      = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    res         = torch.zeros(steps + 1, device=device)
    res[:-1]    = sigmas
    res[-1]     = 0.0
    return res

def _simple(steps, s_min, s_max, device):
    t        = torch.linspace(0, 1, steps + 1, device=device)
    smoothed = t * t * (3.0 - 2.0 * t)
    return s_max - (s_max - s_min) * smoothed

def _ays(steps, s_min, s_max, device):
    t         = torch.linspace(0, 1, steps + 1, device=device)
    ays_curve = 1.0 / (1.0 + torch.exp(-10 * (t - 0.5)))
    rng       = ays_curve.max() - ays_curve.min()
    # Guard: if the range collapses (degenerate steps) avoid division by zero.
    if rng.item() > CONST_EPSILON:
        ays_curve = (ays_curve - ays_curve.min()) / rng
    else:
        ays_curve = torch.zeros_like(ays_curve)
    concentration = torch.exp(-2 * t)
    ays_curve     = ays_curve * 0.7 + concentration * 0.3
    peak          = ays_curve.max()
    if peak.item() > CONST_EPSILON:
        ays_curve = 1.0 - (ays_curve / peak)
    else:
        ays_curve = torch.ones_like(ays_curve)
    return s_min + (s_max - s_min) * ays_curve

def _lin_quad(steps, s_max, threshold, linear_steps, is_rel, device):
    if steps <= 0:
        return torch.tensor([s_max, 0.0], device=device)
    if is_rel and linear_steps is not None:
        linear_count = int(steps * max(0.0, min(1.0, linear_steps / 100.0)))
    else:
        linear_count = steps // 2 if linear_steps is None else min(linear_steps, steps)
    linear_count = max(1, linear_count)
    sigmas   = [i * threshold / max(1, linear_count) for i in range(linear_count)]
    quad_steps = steps - linear_count
    if quad_steps > 0:
        diff = linear_count - threshold * steps
        a    = diff / (linear_count * quad_steps ** 2)
        b    = threshold / linear_count - 2 * diff / (quad_steps ** 2)
        c    = a * linear_count ** 2
        sigmas.extend([a * i ** 2 + b * i + c for i in range(linear_count, steps)])
    sigmas.append(1.0)
    return torch.tensor([1.0 - x for x in sigmas], device=device) * s_max

# Largest tangent argument used by the bong warp. Slopes whose span
# (pi/2 - 0.1) * slope would go past this are held here, so the argument never
# reaches the singularity at pi/2 (slopes up to about 1.034 are unaffected).
BONG_BASE_ANGLE = math.pi / 2 - 0.1
BONG_MAX_ANGLE  = math.pi / 2 - 0.05

def _bong_warp(t, slope):
    span = min(BONG_BASE_ANGLE * slope, BONG_MAX_ANGLE)
    if span <= CONST_EPSILON:
        return t
    return math.tan(t * span) / math.tan(span)

def _bong(steps, s_max, s_min, pivot, s_comp, s_det, device):
    comp_steps = max(1, int(steps * pivot))
    det_steps  = max(1, steps - comp_steps)
    sigmas     = []
    for i in range(comp_steps):
        t      = i / max(comp_steps - 1, 1)
        warped = _bong_warp(t, s_comp)
        sigmas.append(s_max * (1.0 - warped * pivot))
    for i in range(det_steps):
        t      = i / max(det_steps - 1, 1)
        warped = _bong_warp(t, s_det)
        start  = s_max * (1.0 - pivot)
        sigmas.append(start * (1.0 - warped) + s_min * warped)
    res = torch.tensor(sigmas + [s_min], device=device, dtype=torch.float32)
    for i in range(len(res) - 1):
        if res[i] <= res[i + 1]:
            res[i + 1] = max(res[i] * CONST_MONOTONIC_DECAY, res[i] - CONST_EPSILON)
    return res

def _beta(steps, s_min, s_max, alpha, beta, device):
    t          = torch.linspace(0, 1, steps + 1, device=device)
    beta_curve = torch.clamp(
        1.0 - (1.0 - t ** max(alpha, 0.1)) ** max(beta, 0.1), 0.0, 1.0
    )
    sigmas        = s_max * (1.0 - beta_curve) + s_min * beta_curve
    sigmas[0]     = s_max
    sigmas[-1]    = s_min
    return sigmas

def _kl(steps, s_min, s_max, device):
    min_t  = torch.tensor(s_min, dtype=torch.float32, device=device)
    max_t  = torch.tensor(s_max, dtype=torch.float32, device=device)
    adj    = (
        torch.arange(steps, dtype=torch.float32, device=device).div_(steps - 1)
        if steps > 1
        else torch.tensor([0.0], device=device)
    )
    sigmas      = torch.zeros(steps + 1, dtype=torch.float32, device=device)
    sigmas[:-1] = (adj * torch.atan(min_t) + (1 - adj) * torch.atan(max_t)).tan_()
    return sigmas


def get_base_schedule(steps, mode, s_min, s_max, device, **p):
    # Alias: "polynomial" → "poly" for backward compat with Lua mode names.
    if mode == "polynomial":
        mode = "poly"

    if mode == "karras_rho":
        return _native_karras(steps, s_min, s_max, p.get("rho", 7.0), device)

    if mode == "simple":
        return _simple(steps, s_min, s_max, device)

    if mode == "linear_quadratic":
        return _lin_quad(
            steps, s_max,
            p.get("threshold_noise", 0.0025),
            p.get("linear_steps"),
            p.get("linear_steps_relative", False),
            device,
        )

    if mode == "bong_tangent":
        return _bong(
            steps, s_max, s_min,
            p.get("bong_pivot", 0.5),
            p.get("bong_slope_comp", 1.2),
            p.get("bong_slope_detail", 0.8),
            device,
        )

    if mode == "poly":
        return torch.linspace(
            s_max ** (1 / p.get("power", 2.0)),
            s_min ** (1 / p.get("power", 2.0)),
            steps + 1,
            device=device,
        ).pow(p.get("power", 2.0))

    if mode == "beta":
        return _beta(steps, s_min, s_max, p.get("beta_alpha", 0.6), p.get("beta_beta", 0.6), device)

    if mode == "ays":
        return _ays(steps, s_min, s_max, device)

    if mode == "adaptive_linear":
        return torch.linspace(s_max, s_min, steps + 1, device=device)

    if mode == "exponential":
        t        = torch.linspace(0, 1, steps + 1, device=device)
        safe_max = s_max if s_max > 0 else 1e-9
        return safe_max * (s_min / safe_max) ** t

    if mode == "variance_preserving":
        t = torch.linspace(1, 0, steps + 1, device=device)
        return torch.exp(
            (1 - t) * torch.log(torch.tensor(s_min, device=device))
            + t       * torch.log(torch.tensor(s_max, device=device))
        )

    if mode == "blended_curves":
        blend = p.get("blend_factor", 0.5)
        return (
            (1.0 - blend) * _native_karras(steps, s_min, s_max, p.get("rho", 7.0), device)
            + blend * torch.linspace(s_max, s_min, steps + 1, device=device)
        )

    if mode == "kl_optimal":
        return _kl(steps, s_min, s_max, device)

    if mode == "ddim_uniform":
        # BUG FIX v2.1.0: original had torch.flip() which produced ascending
        # sigmas (s_min → s_max). Removed flip; ts now correctly descends
        # 1000 → 0 so sigma descends s_max → s_min.
        max_ts = 1000
        ts     = (
            max_ts - torch.arange(0, steps + 1, device=device) * (max_ts // steps)
        ).float()
        return s_min + (s_max - s_min) * ((ts / max_ts) ** 0.5)

    if mode == "sgm_uniform":
        return s_min + (s_max - s_min) * (
            torch.linspace(999.0, 0, steps + 1, device=device) / 999.0
        )

    # Fallback: exponential decay
    safe_max = s_max if s_max > 0 else 1e-9
    return safe_max * (s_min / safe_max) ** torch.linspace(0, 1, steps + 1, device=device)


# ─────────────────────────────────────────────────────────────────────────────
# Modifiers
# ─────────────────────────────────────────────────────────────────────────────

def apply_lina_warp(sigmas, shift):
    """
    LINA (Linear Noise Approximation) time-axis warp.
    Warps the index domain via t_warped = t^shift.
      shift < 1 : back-loads  steps (more samples at low  sigma → detail  bias)
      shift > 1 : front-loads steps (more samples at high sigma → structure bias)
      shift = 1 : identity (no warp)
    """
    if shift == 1.0:
        return sigmas
    n       = len(sigmas)
    t       = torch.linspace(0, 1, n, device=sigmas.device)
    indices = torch.pow(t, shift) * (n - 1)
    idx_floor = torch.floor(indices).long().clamp(0, n - 1)
    idx_ceil  = torch.ceil(indices).long().clamp(0, n - 1)
    weight    = indices - idx_floor.float()
    warped    = sigmas[idx_floor] * (1.0 - weight) + sigmas[idx_ceil] * weight
    warped[0]  = sigmas[0]
    warped[-1] = sigmas[-1]
    return warped


def apply_sigma_floor(sigmas, floor_val, enforce_monotonic=True):
    """Clamp interior sigma values to floor_val; optionally re-enforce monotonic decay."""
    if floor_val <= 0.0:
        return sigmas
    clamped = sigmas.clone()
    for i in range(1, len(clamped) - 1):
        if clamped[i] < floor_val:
            clamped[i] = floor_val
    if enforce_monotonic:
        for i in range(len(clamped) - 1):
            if clamped[i] <= clamped[i + 1]:
                clamped[i + 1] = max(
                    clamped[i] * CONST_MONOTONIC_DECAY,
                    clamped[i] - CONST_EPSILON,
                )
    return clamped


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def compute_advanced_schedule(
    steps, mode, causal_shift, denoise, denoise_mode, split_schedule,
    mode_b, split_pct, mode_b_start_override, gen_params, min_sigma_floor,
    floor_mode_a_only, s_min, s_max, low_denoise_color_fix, device_str,
):
    device       = torch.device(device_str)
    actual_steps = steps
    if denoise < 1.0:
        d_mode = denoise_mode.split(" ")[0]
        if d_mode in ["Hybrid", "Subtractive"]:
            actual_steps = max(1, int(steps * denoise))

    if split_schedule:
        split_idx   = max(1, min(int(actual_steps * split_pct), actual_steps - 1))
        full_temp   = get_base_schedule(actual_steps, mode, s_min, s_max, device, **gen_params)
        split_val   = full_temp[split_idx].item()
        mode_b_start = mode_b_start_override if mode_b_start_override > 0.0 else split_val

        sig_a        = get_base_schedule(split_idx, mode, split_val, s_max, device, **gen_params)
        sig_a_warped = apply_lina_warp(sig_a, causal_shift)
        if min_sigma_floor > 0.0 and floor_mode_a_only:
            sig_a_warped = apply_sigma_floor(sig_a_warped, min_sigma_floor, False)

        sig_b        = get_base_schedule(actual_steps - split_idx, mode_b, s_min, mode_b_start, device, **gen_params)
        sig_b_warped = apply_lina_warp(sig_b, causal_shift)

        warped_sigmas = torch.cat((sig_a_warped[:-1], sig_b_warped))
        base_sigmas   = warped_sigmas
        # Mode A only: the floor was applied to the first part above.
        # Otherwise it is applied to the whole joined schedule below.
        floor_applied = bool(floor_mode_a_only)
    else:
        base_sigmas   = get_base_schedule(actual_steps, mode, s_min, s_max, device, **gen_params)
        warped_sigmas = apply_lina_warp(base_sigmas, causal_shift)
        floor_applied = False

    if denoise < 1.0 and denoise_mode.startswith("Replaced"):
        full              = get_base_schedule(steps, mode, s_min, s_max, device, **gen_params)
        denoise_start_idx = max(0, min(int(steps * (1.0 - denoise)), len(full) - 1))
        sigma_start       = full[denoise_start_idx].item()
        replaced          = get_base_schedule(steps, mode, s_min, sigma_start, device, **gen_params)
        final_sigmas      = apply_lina_warp(replaced, causal_shift)
    elif denoise < 1.0 and denoise_mode.startswith("Hybrid") and (len(warped_sigmas) - 1) < 3:
        hybrid       = get_base_schedule(3, mode, warped_sigmas[-1].item(), warped_sigmas[0].item(), device, **gen_params)
        final_sigmas = apply_lina_warp(hybrid, causal_shift)
    else:
        final_sigmas = warped_sigmas

    if low_denoise_color_fix > 0.0 and len(final_sigmas) > 1:
        final_sigmas[-1] = max(CONST_EPSILON, final_sigmas[-1] + low_denoise_color_fix * 0.1)

    if min_sigma_floor > 0.0 and not floor_applied:
        final_sigmas = apply_sigma_floor(final_sigmas, min_sigma_floor, True)

    if denoise < 1.0 and denoise_mode.startswith("Replaced"):
        plot_base   = get_base_schedule(steps, mode, s_min, s_max, device, **gen_params)
        plot_warped = apply_lina_warp(plot_base, causal_shift)
    else:
        plot_base, plot_warped = base_sigmas, warped_sigmas

    return final_sigmas, plot_base, plot_warped, "CORE_EXECUTION_SUCCESS"


def compute_basic_schedule(steps, mode, causal_shift, denoise, s_min, s_max, device_str):
    device       = torch.device(device_str)
    actual_steps = max(1, int(steps * denoise)) if denoise < 1.0 else steps
    base_sigmas  = get_base_schedule(actual_steps, mode, s_min, s_max, device)
    warped       = apply_lina_warp(base_sigmas, causal_shift)
    return warped, base_sigmas, "CORE_EXECUTION_SUCCESS"


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    print("🧪 Running self-tests for md_causal_scheduler_core …")
    MODES = [
        "karras_rho", "simple", "linear_quadratic", "bong_tangent", "exponential",
        "poly", "beta", "ays", "sgm_uniform", "ddim_uniform", "adaptive_linear",
        "variance_preserving", "blended_curves", "kl_optimal",
    ]
    GEN_PARAMS = {
        "rho": 7.0, "power": 2.0, "beta_alpha": 0.6, "beta_beta": 0.6,
        "blend_factor": 0.5, "bong_pivot": 0.5, "bong_slope_comp": 1.2,
        "bong_slope_detail": 0.8, "threshold_noise": 0.0025,
        "linear_steps": 10, "linear_steps_relative": False,
    }
    errors = []
    for mode in MODES:
        try:
            s = get_base_schedule(20, mode, 0.006, 1.0, torch.device("cpu"), **GEN_PARAMS)
            assert len(s) == 21, f"{mode}: expected 21 sigmas, got {len(s)}"
            assert s[0].item() >= s[-2].item() - 1e-3, f"{mode}: schedule not descending (s[0]={s[0]:.4f} s[-2]={s[-2]:.4f})"
            print(f"  ✅ {mode:<25}  σ[0]={s[0]:.4f}  σ[-2]={s[-2]:.4f}")
        except Exception as e:
            errors.append(f"  ❌ {mode}: {e}")
            print(errors[-1])

    # Full API test
    final, pb, pw, log = compute_advanced_schedule(
        20, "karras_rho", 1.5, 1.0, "Hybrid (Adaptive Steps)",
        False, "poly", 0.5, 0.0, GEN_PARAMS, 0.0, True, 0.006, 1.0, 0.0, "cpu",
    )
    assert len(final) == 21
    # LINA warp test
    warp_test = compute_basic_schedule(20, "karras_rho", 1.5, 1.0, 0.006, 1.0, "cpu")
    assert len(warp_test[0]) == 21

    if errors:
        print(f"\n❌ {len(errors)} test(s) failed.")
        sys.exit(1)
    print("\n✅ All tests passed.")
