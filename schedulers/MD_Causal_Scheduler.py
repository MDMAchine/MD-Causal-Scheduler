# ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
# █▓▒░                                                                     ░▒▓█
# █▓▒░          MD_Causal_Scheduler — LINA Scheduler Engine v2.1.0         ░▒▓█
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
# ║ DESCRIPTION:
# ║   Production-grade scheduler combining 14 precision noise curves with
# ║   LINA causal time warping for audio generation (ACE-Step) and image /
# ║   video diffusion. Implements structural coherence enforcement via the
# ║   sigma floor and split-schedule dual-mode architecture.
# ║
# ║ FEATURES:
# ║   ✔ LINA Time Warping:  shift >1.0 = structure bias, <1.0 = detail bias.
# ║   ✔ 14 Scheduler Modes: Karras, Bong Tangent, AYS, Lin-Quad, Beta, etc.
# ║   ✔ Sigma Floor Control: prevent noise dips with monotonic enforcement.
# ║   ✔ Split Schedule:      two independent curves joined at a pivot point.
# ║   ✔ Three node variants: Advanced | Basic | Lite.
# ╚════════════════════════════════════════════════════════════════════════════

import os
import sys
import io
import json
import math
import time
import logging
import traceback

import torch
import numpy as np
import comfy.model_management

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
CONST_PLOT_DPI            = 120
CONST_FALLBACK_SIGMA_MIN  = 0.006
CONST_FALLBACK_SIGMA_MAX  = 1.000

# ─────────────────────────────────────────────────────────────────────────────
# Optional plot dependencies
# ─────────────────────────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logging.warning("[MD_Causal_Scheduler] matplotlib not available — plotting disabled.")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    logging.warning("[MD_Causal_Scheduler] Pillow not available — plotting disabled.")

# ─────────────────────────────────────────────────────────────────────────────
# Core math engine import
# Search: ./core/  then ../core/  relative to this file's location.
# ─────────────────────────────────────────────────────────────────────────────
def _find_core():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "core"),
        os.path.join(here, "..", "core"),
    ]
    for path in candidates:
        abs_path = os.path.abspath(path)
        if os.path.isdir(abs_path) and abs_path not in sys.path:
            sys.path.insert(0, abs_path)


_find_core()

CAUSAL_CORE_LOADED = False
causal_core        = None

try:
    import md_causal_scheduler_core as causal_core  # type: ignore
    CAUSAL_CORE_LOADED = True
    logging.info(f"[MD_Causal] Core loaded from: {causal_core.__file__}")
except ImportError:
    logging.error(
        "[MD_Causal] CRITICAL: md_causal_scheduler_core not found. "
        "Ensure core/md_causal_scheduler_core.py is present."
    )


# ─────────────────────────────────────────────────────────────────────────────
# PerformanceProfiler
# ─────────────────────────────────────────────────────────────────────────────
class PerformanceProfiler:
    def __init__(self, enabled=True):
        self.enabled     = enabled
        self.timings     = {}
        self.start_times = {}

    def start(self, name):
        if self.enabled:
            self.start_times[name] = time.perf_counter()

    def stop(self, name):
        if not self.enabled or name not in self.start_times:
            return
        elapsed = time.perf_counter() - self.start_times.pop(name)
        self.timings.setdefault(name, []).append(elapsed)

    def get_total_time(self):
        return sum(sum(v) for v in self.timings.values()) if self.timings else 0.0

    def print_report(self):
        if not self.enabled or not self.timings:
            return
        print("\n⏱️  PERFORMANCE:")
        print(f"    • Total: {self.get_total_time():.3f}s")
        for name, times in sorted(self.timings.items()):
            avg = sum(times) / len(times)
            suffix = f"avg ({len(times)}x)" if len(times) > 1 else ""
            print(f"    • {name}: {avg:.3f}s {suffix}")


# ─────────────────────────────────────────────────────────────────────────────
# Shared base class
# ─────────────────────────────────────────────────────────────────────────────
class CausalBase:
    SCHEDULER_MODES = [
        "karras_rho", "simple", "linear_quadratic", "bong_tangent", "exponential",
        "poly", "beta", "ays", "sgm_uniform", "ddim_uniform", "adaptive_linear",
        "variance_preserving", "blended_curves", "kl_optimal",
    ]

    PRESETS = {
        "Custom":                     None,
        "Audio: Vocals (Coherent)":   {"mode": "karras_rho",      "rho": 3.0,  "causal_shift": 1.2},
        "Audio: Drums (Transient)":   {"mode": "bong_tangent",    "bong_preset": "detail_focus", "causal_shift": 0.9},
        "Video: Smooth Motion":       {"mode": "ays",             "causal_shift": 1.5},
        "Video: Texture Fix":         {"mode": "linear_quadratic","causal_shift": 0.8},
    }

    def _apply_preset(self, preset_name, **kwargs):
        if preset_name == "Custom" or preset_name not in self.PRESETS:
            return kwargs
        for key, value in self.PRESETS[preset_name].items():
            kwargs[key] = value
        return kwargs

    def _apply_bong_preset(self, preset):
        presets = {
            "composition_focus": (0.7, 1.5, 0.5),
            "balanced":          (0.5, 1.2, 0.8),
            "detail_focus":      (0.3, 0.8, 1.2),
        }
        return presets.get(preset, (0.5, 1.2, 0.8))

    def _plot_causal(self, base_sigmas, warped_full, final_sigmas, shift, mode, **kwargs):
        if not MATPLOTLIB_AVAILABLE or not PIL_AVAILABLE:
            return torch.zeros((1, 64, 64, 3))
        try:
            plt.style.use("dark_background")
            fig, ax = plt.subplots(figsize=(12, 6))

            y_base   = base_sigmas.cpu().numpy()
            y_warped = warped_full.cpu().numpy()
            y_final  = final_sigmas.cpu().numpy()
            x_base   = np.arange(len(y_base))
            x_final  = np.arange(len(y_base) - len(y_final), len(y_base))

            ax.plot(x_base,  y_base,   color="#666666", linestyle="--", linewidth=1.2, alpha=0.5, label="Base (No Warp)",             zorder=1)
            ax.plot(x_base,  y_warped, color="#00AA66", linewidth=2.0,  alpha=0.7,    label=f"LINA Warped (shift={shift:.2f})",       zorder=2)
            ax.plot(x_final, y_final,  color="#00FF99", linewidth=3.0,                label="Active Schedule",                        zorder=3)

            if len(y_final) < len(y_base):
                ax.axvspan(x_final[0], x_final[-1], color="#00FF99", alpha=0.08, zorder=0)

            ax.fill_between(x_base, y_base, y_warped, where=(y_warped >= y_base), color="#00FF99", alpha=0.12,
                            label="Structure Bias" if shift > 1.0 else None)
            ax.fill_between(x_base, y_base, y_warped, where=(y_warped < y_base),  color="#FF9900", alpha=0.12,
                            label="Detail Bias"    if shift < 1.0 else None)

            split_enabled = kwargs.get("split_enabled", False)
            if split_enabled:
                split_pct = kwargs.get("split_pct", 0.5)
                mode_b    = kwargs.get("mode_b", "?")
                split_idx = int(len(y_base) * split_pct)
                ax.axvline(x=split_idx, color="#FF00FF", linestyle=":", linewidth=2, alpha=0.6,
                           label=f"Split @ {split_pct*100:.0f}%")
                mid_a = split_idx // 2
                mid_b = split_idx + (len(y_base) - split_idx) // 2
                for x_, label_ in [(mid_a, f"A\n{mode}"), (mid_b, f"B\n{mode_b}")]:
                    color_ = "#00FF99" if x_ == mid_a else "#FF00FF"
                    ax.text(x_, ax.get_ylim()[1] * 0.95, label_, ha="center", va="top", fontsize=9,
                            color=color_, bbox=dict(boxstyle="round,pad=0.4", facecolor="#222222", alpha=0.7))

            min_sigma_floor = kwargs.get("min_sigma_floor", 0.0)
            if min_sigma_floor > 0.0:
                ax.axhline(y=min_sigma_floor, color="#FF0000", linestyle="-.", linewidth=2, alpha=0.7,
                           label=f"Sigma Floor ({min_sigma_floor:.3f})", zorder=4)
                if len(y_final) > 2 and y_final[1:-1].min() >= min_sigma_floor * 0.999:
                    ax.text(len(y_base) * 0.98, min_sigma_floor * 1.05, "FLOOR ACTIVE", ha="right", va="bottom",
                            fontsize=8, color="#FF0000", fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.3", facecolor="#330000", alpha=0.8))

            # Parameter info box
            lines = [
                f"[MODE] {mode.upper()}",
                *self._mode_param_lines(mode, **kwargs),
                "",
                "[WARP] LINA:",
                f"   Shift: {shift:.2f}",
                f"   Effect: {'Structure Bias' if shift > 1.0 else 'Detail Bias' if shift < 1.0 else 'Identity'}",
                "",
                "[SCHEDULE]:",
                f"   Total Steps:  {len(y_base)-1}",
                f"   Active Steps: {len(y_final)-1}",
                f"   Denoise:      {len(y_final)/max(len(y_base),1)*100:.1f}%",
                "",
                "[SIGMA RANGE]:",
                f"   Start: {y_final[0]:.4f}",
                f"   End:   {y_final[-1]:.4f}",
                f"   Span:  {y_final[0]-y_final[-1]:.4f}",
            ]
            ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, fontsize=7.5,
                    verticalalignment="top", family="monospace", color="#CCCCCC",
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="#1a1a1a", edgecolor="#00FF99",
                              linewidth=1.5, alpha=0.9))

            ax.set_title(f"LINA Causal Scheduler | {mode.upper()}  (σ {y_final[0]:.3f} → {y_final[-1]:.3f})",
                         fontweight="bold", fontsize=11, pad=15, color="#00FF99")
            ax.set_xlabel("Sampling Steps",      fontsize=10, color="#AAAAAA")
            ax.set_ylabel("Noise Level (σ)",     fontsize=10, color="#AAAAAA")
            ax.grid(True, alpha=0.15, linestyle=":", linewidth=0.5)
            ax.legend(loc="upper right", fontsize=8, framealpha=0.8, fancybox=True)
            plt.tight_layout()

            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=CONST_PLOT_DPI,
                        facecolor="#0d0d0d", pad_inches=0.1)
            buf.seek(0)
            plt.close(fig)

            img = Image.open(buf).convert("RGB")
            return torch.from_numpy(np.array(img).astype(np.float32) / 255.0).unsqueeze(0)

        except Exception as e:
            logging.error(f"[MD_Causal] Plot error: {e}\n{traceback.format_exc()}")
            return torch.zeros((1, 64, 64, 3))

    def _mode_param_lines(self, mode, **kwargs):
        if mode == "karras_rho":     return [f"   Rho: {kwargs.get('rho', 7.0):.2f}"]
        if mode == "bong_tangent":   return [f"   Pivot: {kwargs.get('bong_pivot', 0.5):.2f}",
                                             f"   Slopes: {kwargs.get('bong_slope_comp', 1.2):.2f} / {kwargs.get('bong_slope_detail', 0.8):.2f}"]
        if mode == "linear_quadratic": return [f"   Linear Steps: {kwargs.get('linear_steps', 15)}{'%' if kwargs.get('linear_steps_relative') else ''}"]
        if mode == "poly":           return [f"   Power: {kwargs.get('power', 2.0):.1f}"]
        if mode == "beta":           return [f"   α={kwargs.get('beta_alpha', 0.6):.2f}  β={kwargs.get('beta_beta', 0.6):.2f}"]
        if mode == "blended_curves": return [f"   Blend: {kwargs.get('blend_factor', 0.5):.2f}"]
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Node: MD_Causal_Scheduler  (Advanced — full feature set)
# ─────────────────────────────────────────────────────────────────────────────
class MD_Causal_Scheduler(CausalBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {
                    "tooltip": "DIFFUSION MODEL\n• The model to extract native sigma range from.",
                }),
                "steps": ("INT", {
                    "default": 30, "min": 1,
                    "tooltip": "SAMPLING STEPS\n• Total denoising iterations.",
                }),
                "mode": (cls.SCHEDULER_MODES, {
                    "tooltip": "SCHEDULER MODE\n• Primary base noise curve.",
                }),
                "causal_shift": ("FLOAT", {
                    "default": 1.5, "min": 0.1, "max": 5.0, "step": 0.01,
                    "tooltip": (
                        "LINA CAUSAL SHIFT\n"
                        "• >1.0 = structure bias (more steps at high σ).\n"
                        "• <1.0 = detail  bias (more steps at low  σ).\n"
                        "• 1.0  = identity (no warp)."
                    ),
                }),
                "denoise": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "DENOISE STRENGTH\n• 1.0 = full diffusion from noise.",
                }),
                "denoise_mode": (
                    ["Hybrid (Adaptive Steps)", "Subtractive (Slice)", "Replaced (Full Steps)"],
                    {
                        "tooltip": (
                            "DENOISE MODE\n"
                            "• Hybrid     — adaptive step count (best general choice).\n"
                            "• Subtractive— direct step count reduction.\n"
                            "• Replaced   — full steps in a narrowed sigma range."
                        ),
                    },
                ),
                "split_schedule": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "SPLIT SCHEDULE\n• Combine two different base curves at a pivot point.",
                }),
                "mode_b": (cls.SCHEDULER_MODES, {
                    "tooltip": "MODE B\n• Secondary scheduler mode for the second half of a split schedule.",
                }),
                "split_pct": ("FLOAT", {
                    "default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "SPLIT PERCENTAGE\n• Pivot point (0.25 = Mode A for first 25%, Mode B for rest).",
                }),
                "mode_b_start_override": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "MODE B START SIGMA OVERRIDE\n• 0.0 = auto (use junction sigma from Mode A).",
                }),
                "rho": ("FLOAT", {
                    "default": 7.0, "min": 1.0, "max": 20.0, "step": 0.1,
                    "tooltip": "RHO\n• Karras/blended curvature. Higher = more steps at low σ.",
                }),
                "bong_pivot": ("FLOAT", {
                    "default": 0.5, "min": 0.05, "max": 0.95, "step": 0.01,
                    "tooltip": "BONG PIVOT\n• Fraction of steps in the compression (high-σ) phase.",
                }),
                "bong_preset": (
                    ["custom", "composition_focus", "balanced", "detail_focus"],
                    {
                        "default": "balanced",
                        "tooltip": (
                            "BONG PRESET\n"
                            "• composition_focus — heavy structure emphasis.\n"
                            "• balanced          — default blend.\n"
                            "• detail_focus      — heavy detail emphasis."
                        ),
                    },
                ),
                "bong_slope_comp": ("FLOAT", {
                    "default": 1.2, "min": 0.1, "max": 4.0, "step": 0.01,
                    "tooltip": "BONG SLOPE (COMPRESSION)\n• Tangent slope in the high-σ phase.",
                }),
                "bong_slope_detail": ("FLOAT", {
                    "default": 0.8, "min": 0.1, "max": 4.0, "step": 0.01,
                    "tooltip": "BONG SLOPE (DETAIL)\n• Tangent slope in the low-σ phase.",
                }),
                "linear_steps": ("INT", {
                    "default": 15, "min": 1,
                    "tooltip": "LINEAR STEPS\n• Steps in the linear phase of lin-quad mode.",
                }),
                "linear_steps_relative": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "RELATIVE LINEAR STEPS\n• If True, linear_steps is treated as a percentage.",
                }),
                "power": ("FLOAT", {
                    "default": 2.0, "min": 0.1, "max": 8.0, "step": 0.1,
                    "tooltip": "POWER\n• Polynomial exponent. 2 = quadratic, 1 = linear.",
                }),
                "beta_alpha": ("FLOAT", {
                    "default": 0.6, "min": 0.1, "max": 5.0, "step": 0.01,
                    "tooltip": "BETA ALPHA\n• Beta distribution α parameter.",
                }),
                "beta_beta": ("FLOAT", {
                    "default": 0.6, "min": 0.1, "max": 5.0, "step": 0.01,
                    "tooltip": "BETA BETA\n• Beta distribution β parameter.",
                }),
                "threshold_noise": ("FLOAT", {
                    "default": 0.0025, "min": 0.0, "step": 0.0001,
                    "tooltip": "THRESHOLD NOISE\n• Lin-quad threshold / noise floor for the linear phase.",
                }),
                "blend_factor": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "BLEND FACTOR\n• 0 = pure Karras, 1 = pure Linear for blended_curves mode.",
                }),
                "low_denoise_color_fix": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "LOW-DENOISE COLOR FIX\n• Applies a small sigma bump at the terminal step to correct color drift at low denoise strengths.",
                }),
                "min_sigma_floor": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001,
                    "tooltip": "MINIMUM SIGMA FLOOR\n• Clamp interior sigmas to this value. 0 = disabled.",
                }),
                "floor_mode_a_only": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "FLOOR: MODE A ONLY\n• Apply sigma floor only to the first (Mode A) section of a split schedule.",
                }),
                "use_sigma_override": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "SIGMA OVERRIDE\n• Ignore model's native sigma range and use the values below.",
                }),
                "start_sigma_override": ("FLOAT", {
                    "default": 1.0000, "min": 0.0, "step": 0.0001,
                    "tooltip": "START SIGMA OVERRIDE\n• Maximum sigma when override is enabled.",
                }),
                "end_sigma_override": ("FLOAT", {
                    "default": 0.0060, "min": 0.0, "step": 0.0001,
                    "tooltip": "END SIGMA OVERRIDE\n• Minimum sigma when override is enabled.",
                }),
                "debug_mode": (
                    ["0 - Silent", "1 - Info"],
                    {"default": "1 - Info"},
                ),
            },
            "optional": {
                "preset": (list(cls.PRESETS.keys()), {"default": "Custom"}),
            },
        }

    RETURN_TYPES  = ("SIGMAS", "IMAGE", "STRING")
    RETURN_NAMES  = ("sigmas",  "causal_plot", "info")
    FUNCTION      = "generate"
    CATEGORY      = "MD_Nodes/Schedulers"

    def generate(
        self, model, steps, mode, causal_shift, denoise, denoise_mode,
        split_schedule, mode_b, split_pct, mode_b_start_override,
        rho, bong_pivot, bong_preset, bong_slope_comp, bong_slope_detail,
        linear_steps, linear_steps_relative, power, beta_alpha, beta_beta,
        threshold_noise, blend_factor, low_denoise_color_fix,
        min_sigma_floor=0.0, floor_mode_a_only=True,
        use_sigma_override=False, start_sigma_override=1.0, end_sigma_override=0.006,
        debug_mode="1 - Info", preset="Custom",
    ):
        debug_level = int(debug_mode.split(" ")[0])
        profiler    = PerformanceProfiler(enabled=(debug_level >= 1))
        profiler.start("total")

        device     = comfy.model_management.get_torch_device()
        device_str = str(device)

        # Apply preset overrides
        kw = dict(
            mode=mode, causal_shift=causal_shift, denoise=denoise,
            denoise_mode=denoise_mode, split_schedule=split_schedule,
            mode_b=mode_b, split_pct=split_pct,
            mode_b_start_override=mode_b_start_override,
            rho=rho, bong_pivot=bong_pivot, bong_preset=bong_preset,
            bong_slope_comp=bong_slope_comp, bong_slope_detail=bong_slope_detail,
            linear_steps=linear_steps, linear_steps_relative=linear_steps_relative,
            power=power, beta_alpha=beta_alpha, beta_beta=beta_beta,
            threshold_noise=threshold_noise, blend_factor=blend_factor,
        )
        kw = self._apply_preset(preset, **kw)

        # Apply bong preset (overrides individual slope params)
        if kw["mode"] == "bong_tangent" and kw["bong_preset"] != "custom":
            p_, sc_, sd_ = self._apply_bong_preset(kw["bong_preset"])
            kw["bong_pivot"], kw["bong_slope_comp"], kw["bong_slope_detail"] = p_, sc_, sd_

        # Resolve sigma range
        if use_sigma_override:
            s_min, s_max = end_sigma_override, start_sigma_override
        else:
            try:
                ms    = model.get_model_object("model_sampling")
                s_min = float(ms.sigma_min)
                s_max = float(ms.sigma_max)
            except Exception:
                s_min, s_max = CONST_FALLBACK_SIGMA_MIN, CONST_FALLBACK_SIGMA_MAX

        gen_params = {
            "rho":                     kw["rho"],
            "blend_factor":            kw["blend_factor"],
            "power":                   kw["power"],
            "threshold_noise":         kw["threshold_noise"],
            "linear_steps":            kw["linear_steps"],
            "linear_steps_relative":   kw["linear_steps_relative"],
            "beta_alpha":              kw["beta_alpha"],
            "beta_beta":               kw["beta_beta"],
            "bong_pivot":              kw["bong_pivot"],
            "bong_slope_comp":         kw["bong_slope_comp"],
            "bong_slope_detail":       kw["bong_slope_detail"],
        }

        profiler.start("math")
        final = p_base = p_warped = None

        if CAUSAL_CORE_LOADED:
            try:
                final, p_base, p_warped, _ = causal_core.compute_advanced_schedule(
                    steps, kw["mode"], kw["causal_shift"], kw["denoise"],
                    kw["denoise_mode"], kw["split_schedule"], kw["mode_b"],
                    kw["split_pct"], kw["mode_b_start_override"],
                    gen_params, min_sigma_floor, floor_mode_a_only,
                    s_min, s_max, low_denoise_color_fix, device_str,
                )
            except Exception as e:
                logging.error(f"[MD_Causal] Core raised: {e}\n{traceback.format_exc()}")
        profiler.stop("math")

        # Failsafe linear fallback
        if final is None:
            logging.warning("[MD_Causal] ⚠️  Using linear fallback (core not loaded / raised).")
            actual     = max(1, int(steps * kw["denoise"])) if kw["denoise"] < 1.0 else steps
            final      = torch.linspace(s_max, s_min, actual + 1, device=device)
            p_base     = final
            p_warped   = final

        profiler.start("plot")
        plot_kw = {
            "split_enabled":        kw["split_schedule"],
            "mode_b":               kw["mode_b"],
            "split_pct":            kw["split_pct"],
            "mode_b_start_override": kw["mode_b_start_override"],
            "denoise_mode":         kw["denoise_mode"],
            "min_sigma_floor":      min_sigma_floor,
            "floor_mode_a_only":    floor_mode_a_only,
            **gen_params,
        }
        plot = self._plot_causal(p_base, p_warped, final, kw["causal_shift"], kw["mode"], **plot_kw)
        profiler.stop("plot")

        info = json.dumps({
            "mode":           kw["mode"],
            "causal_shift":   kw["causal_shift"],
            "steps":          steps,
            "final_steps":    len(final) - 1,
            "denoise":        kw["denoise"],
            "denoise_mode":   kw["denoise_mode"],
            "sigma_range":    {"start": float(final[0]), "end": float(final[-1]),
                               "span": float(final[0] - final[-1])},
            "params":         gen_params,
        }, indent=2)

        profiler.stop("total")
        if debug_level >= 1:
            print("\n" + "=" * 60)
            print("📊 MD_Causal_Scheduler — REPORT")
            print("=" * 60)
            print(f"    • Mode:   {kw['mode'].upper()}")
            print(f"    • Shift:  {kw['causal_shift']:.4f}")
            print(f"    • Sigma:  {float(final[0]):.4f} → {float(final[-1]):.4f}")
            profiler.print_report()
            print("=" * 60)

        return (final, plot, info)


# ─────────────────────────────────────────────────────────────────────────────
# Node: MD_Causal_Scheduler_Basic
# ─────────────────────────────────────────────────────────────────────────────
class MD_Causal_Scheduler_Basic(CausalBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model":        ("MODEL",),
                "steps":        ("INT",   {"default": 30, "min": 1}),
                "mode":         (cls.SCHEDULER_MODES,),
                "causal_shift": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 5.0, "step": 0.01}),
                "denoise":      ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "debug_mode":   (["0 - Silent", "1 - Info"], {"default": "0 - Silent"}),
            },
        }

    RETURN_TYPES  = ("SIGMAS", "IMAGE")
    RETURN_NAMES  = ("sigmas", "causal_plot")
    FUNCTION      = "generate"
    CATEGORY      = "MD_Nodes/Schedulers"

    def generate(self, model, steps, mode, causal_shift, denoise, debug_mode="0 - Silent"):
        device = comfy.model_management.get_torch_device()
        try:
            ms    = model.get_model_object("model_sampling")
            s_min = float(ms.sigma_min)
            s_max = float(ms.sigma_max)
        except Exception:
            s_min, s_max = CONST_FALLBACK_SIGMA_MIN, CONST_FALLBACK_SIGMA_MAX

        final = p_base = None

        if CAUSAL_CORE_LOADED:
            try:
                final, p_base, _ = causal_core.compute_basic_schedule(
                    steps, mode, causal_shift, denoise, s_min, s_max, str(device)
                )
            except Exception as e:
                logging.error(f"[MD_Causal_Basic] Core raised: {e}")

        if final is None:
            actual = max(1, int(steps * denoise)) if denoise < 1.0 else steps
            final  = torch.linspace(s_max, s_min, actual + 1, device=device)
            p_base = final

        plot = self._plot_causal(p_base, final, final, causal_shift, mode)
        return (final, plot)


# ─────────────────────────────────────────────────────────────────────────────
# Node: MD_Causal_Scheduler_Lite  (SIGMAS only, Karras + LINA)
# ─────────────────────────────────────────────────────────────────────────────
class MD_Causal_Scheduler_Lite(CausalBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model":        ("MODEL",),
                "steps":        ("INT",   {"default": 30, "min": 1}),
                "causal_shift": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 5.0, "step": 0.01}),
                "denoise":      ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION     = "generate"
    CATEGORY     = "MD_Nodes/Schedulers"

    def generate(self, model, steps, causal_shift, denoise):
        device = comfy.model_management.get_torch_device()
        try:
            ms    = model.get_model_object("model_sampling")
            s_min = float(ms.sigma_min)
            s_max = float(ms.sigma_max)
        except Exception:
            s_min, s_max = CONST_FALLBACK_SIGMA_MIN, CONST_FALLBACK_SIGMA_MAX

        final = None
        if CAUSAL_CORE_LOADED:
            try:
                final, _, _ = causal_core.compute_basic_schedule(
                    steps, "karras_rho", causal_shift, denoise, s_min, s_max, str(device)
                )
            except Exception:
                pass

        if final is None:
            actual = max(1, int(steps * denoise)) if denoise < 1.0 else steps
            final  = torch.linspace(s_max, s_min, actual + 1, device=device)

        return (final,)


# ─────────────────────────────────────────────────────────────────────────────
# ComfyUI registration
# ─────────────────────────────────────────────────────────────────────────────
NODE_CLASS_MAPPINGS = {
    "MD_Causal_Scheduler":       MD_Causal_Scheduler,
    "MD_Causal_Scheduler_Basic": MD_Causal_Scheduler_Basic,
    "MD_Causal_Scheduler_Lite":  MD_Causal_Scheduler_Lite,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MD_Causal_Scheduler":       "MD: Causal Scheduler (Advanced) 📈",
    "MD_Causal_Scheduler_Basic": "MD: Causal Scheduler (Basic) 📉",
    "MD_Causal_Scheduler_Lite":  "MD: Causal Scheduler (Lite) ⚡",
}
