// ============================================================================
// md_causal_scheduler_core.hpp — C++ Header-Only Port v2.1.0
// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Alexander Allan (MDMAchine) — A&E Concepts
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details: https://www.gnu.org/licenses/
// ============================================================================
//
// Port of md_causal_scheduler_core.py to a single-include C++ header.
// Requires only the C++17 standard library (<cmath>, <vector>, <string>,
// <algorithm>, <stdexcept>). No BLAS, no PyTorch, no external deps.
//
// USAGE
//   #include "md_causal_scheduler_core.hpp"
//   using namespace md_causal;
//
//   ScheduleParams p;
//   p.rho = 7.0f;
//
//   auto sigmas = get_base_schedule(30, "karras_rho", 0.006f, 1.0f, p);
//   apply_lina_warp(sigmas, 1.5f);    // in-place LINA warp
//
// All generators return std::vector<float> of length (steps + 1):
//   [sigma_0, sigma_1, ..., sigma_{steps-1}, terminal_zero_or_s_min]
//
// ============================================================================

#pragma once

#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>

namespace md_causal {

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────
static constexpr float EPSILON        = 1e-6f;
static constexpr float MONOTONIC_DECAY = 0.99f;

// ─────────────────────────────────────────────────────────────────────────────
// Tunable parameters passed to get_base_schedule()
// ─────────────────────────────────────────────────────────────────────────────
struct ScheduleParams {
    // Karras / blended
    float rho               = 7.0f;
    // Polynomial
    float power             = 2.0f;
    // Beta distribution
    float beta_alpha        = 0.6f;
    float beta_beta         = 0.6f;
    // Blended curves
    float blend_factor      = 0.5f;
    // Bong tangent
    float bong_pivot        = 0.5f;
    float bong_slope_comp   = 1.2f;
    float bong_slope_detail = 0.8f;
    // Linear-quadratic
    float threshold_noise   = 0.0025f;
    int   linear_steps      = 15;
    bool  linear_steps_relative = false;
};

// ─────────────────────────────────────────────────────────────────────────────
// Internal detail namespace — do not call directly
// ─────────────────────────────────────────────────────────────────────────────
namespace detail {

inline float clampf(float v, float lo, float hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

// linspace helper: returns n+1 values from a to b inclusive
inline std::vector<float> linspace(float a, float b, int count) {
    std::vector<float> v(count);
    if (count == 1) { v[0] = a; return v; }
    for (int i = 0; i < count; ++i)
        v[i] = a + (b - a) * ((float)i / (float)(count - 1));
    return v;
}

// ── 1. Karras (rho) ─────────────────────────────────────────────────────────
// sigma[i] = (s_max^(1/rho) + ramp[i] * (s_min^(1/rho) − s_max^(1/rho)))^rho
// ramp: linspace(0,1, steps) — steps active sigmas + terminal 0.
inline std::vector<float> karras(int steps, float s_min, float s_max, float rho) {
    std::vector<float> out(steps + 1, 0.0f);
    float inv_rho     = 1.0f / rho;
    float min_inv_rho = std::pow(s_min, inv_rho);
    float max_inv_rho = std::pow(s_max, inv_rho);
    for (int i = 0; i < steps; ++i) {
        float t  = (steps > 1) ? (float)i / (float)(steps - 1) : 0.0f;
        out[i]   = std::pow(max_inv_rho + t * (min_inv_rho - max_inv_rho), rho);
    }
    out[steps] = 0.0f;
    return out;
}

// ── 2. Simple (smoothstep / cubic Hermite) ──────────────────────────────────
// sigma[i] = s_max − (s_max − s_min) * smoothstep(t)   t = i/steps
inline std::vector<float> simple(int steps, float s_min, float s_max) {
    std::vector<float> out(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        float t        = (float)i / (float)steps;
        float smoothed = t * t * (3.0f - 2.0f * t);
        out[i]         = s_max - (s_max - s_min) * smoothed;
    }
    return out;
}

// ── 3. Adaptive linear ──────────────────────────────────────────────────────
inline std::vector<float> adaptive_linear(int steps, float s_min, float s_max) {
    std::vector<float> out(steps + 1);
    for (int i = 0; i <= steps; ++i)
        out[i] = s_max - (s_max - s_min) * ((float)i / (float)steps);
    return out;
}

// ── 4. Exponential decay ────────────────────────────────────────────────────
// sigma[i] = s_max * (s_min / s_max)^t
inline std::vector<float> exponential(int steps, float s_min, float s_max) {
    std::vector<float> out(steps + 1);
    float safe_max = std::max(s_max, 1e-9f);
    for (int i = 0; i <= steps; ++i) {
        float t = (float)i / (float)steps;
        out[i]  = safe_max * std::pow(s_min / safe_max, t);
    }
    return out;
}

// ── 5. Polynomial (power curve) ─────────────────────────────────────────────
// linspace(s_max^(1/power), s_min^(1/power), steps+1)^power
inline std::vector<float> poly(int steps, float s_min, float s_max, float power) {
    std::vector<float> out(steps + 1);
    float safe_p = std::max(power, 0.1f);
    float lo     = std::pow(s_min, 1.0f / safe_p);
    float hi     = std::pow(s_max, 1.0f / safe_p);
    for (int i = 0; i <= steps; ++i) {
        float t  = (float)i / (float)steps;
        out[i]   = std::pow(hi + t * (lo - hi), safe_p);
    }
    return out;
}

// ── 6. Beta distribution curve ──────────────────────────────────────────────
// beta_curve = clamp(1 − (1 − t^α)^β, 0, 1)
// sigma[i] = s_max*(1−curve) + s_min*curve
inline std::vector<float> beta_sched(int steps, float s_min, float s_max,
                                      float alpha, float beta_p) {
    std::vector<float> out(steps + 1);
    float a = std::max(alpha, 0.1f);
    float b = std::max(beta_p, 0.1f);
    for (int i = 0; i <= steps; ++i) {
        float t          = (float)i / (float)steps;
        float beta_curve = clampf(1.0f - std::pow(1.0f - std::pow(t, a), b), 0.0f, 1.0f);
        out[i]           = s_max * (1.0f - beta_curve) + s_min * beta_curve;
    }
    out[0]     = s_max;
    out[steps] = s_min;
    return out;
}

// ── 7. AYS (adaptive yield schedule) ────────────────────────────────────────
// Three-pass: sigmoid normalize → blend with concentration → invert.
inline std::vector<float> ays(int steps, float s_min, float s_max) {
    int n = steps + 1;
    std::vector<float> sig(n), out(n);

    // Pass 1: raw sigmoid
    float sig_min = 1e30f, sig_max = -1e30f;
    for (int i = 0; i < n; ++i) {
        float t  = (float)i / (float)steps;
        sig[i]   = 1.0f / (1.0f + std::exp(-10.0f * (t - 0.5f)));
        sig_min  = std::min(sig_min, sig[i]);
        sig_max  = std::max(sig_max, sig[i]);
    }

    // Pass 2: normalize then blend with concentration
    float blend_max = -1e30f;
    float rng       = sig_max - sig_min;
    for (int i = 0; i < n; ++i) {
        float t    = (float)i / (float)steps;
        float norm = (rng > EPSILON) ? (sig[i] - sig_min) / rng : 0.0f;
        float conc = std::exp(-2.0f * t);
        sig[i]     = norm * 0.7f + conc * 0.3f;
        blend_max  = std::max(blend_max, sig[i]);
    }

    // Pass 3: invert and scale
    for (int i = 0; i < n; ++i) {
        float v = (blend_max > EPSILON) ? 1.0f - sig[i] / blend_max : 0.0f;
        out[i]  = s_min + (s_max - s_min) * v;
    }
    return out;
}

// ── 8. Bong tangent (two-phase tangent schedule) ────────────────────────────
// Phase A: compression  (0 → pivot)   using tangent warp with slope_comp
// Phase B: detail       (pivot → end) using tangent warp with slope_det
// The tangent span (pi/2 - 0.1) * slope is held at pi/2 - 0.05 so the argument
// never reaches the singularity at pi/2 (slopes up to about 1.034 are unaffected).
inline float bong_warp(float t, float slope) {
    const float base_angle = (float)M_PI / 2.0f - 0.1f;
    const float max_angle  = (float)M_PI / 2.0f - 0.05f;
    const float span       = std::min(base_angle * slope, max_angle);
    if (span <= EPSILON) return t;
    return std::tan(t * span) / std::tan(span);
}

inline std::vector<float> bong(int steps, float s_min, float s_max,
                                float pivot, float slope_comp, float slope_det) {
    int comp_steps = std::max(1, (int)((float)steps * pivot));
    int det_steps  = std::max(1, steps - comp_steps);
    // Ensure total doesn't exceed steps
    if (comp_steps + det_steps > steps) det_steps = steps - comp_steps;

    std::vector<float> out(steps + 1);

    // Compression phase
    for (int i = 0; i < comp_steps; ++i) {
        float t      = (comp_steps > 1) ? (float)i / (float)(comp_steps - 1) : 0.0f;
        float warped = bong_warp(t, slope_comp);
        out[i]       = s_max * (1.0f - warped * pivot);
    }

    // Detail phase
    for (int i = 0; i < det_steps; ++i) {
        float t      = (det_steps > 1) ? (float)i / (float)(det_steps - 1) : 0.0f;
        float warped = bong_warp(t, slope_det);
        float start  = s_max * (1.0f - pivot);
        out[comp_steps + i] = start * (1.0f - warped) + s_min * warped;
    }
    out[steps] = s_min;

    // Enforce monotonic decay
    for (int i = 0; i < steps; ++i) {
        if (out[i] <= out[i + 1])
            out[i + 1] = std::max(out[i] * MONOTONIC_DECAY, out[i] - EPSILON);
    }
    return out;
}

// ── 9. Linear-quadratic ─────────────────────────────────────────────────────
// Linear phase (0→threshold) then quadratic continuation.
inline std::vector<float> linear_quadratic(int steps, float s_max,
                                            float threshold,
                                            int   linear_steps_count,
                                            bool  is_relative) {
    if (steps <= 0)
        return {s_max, 0.0f};

    int linear_count;
    if (is_relative) {
        float frac   = clampf((float)linear_steps_count / 100.0f, 0.0f, 1.0f);
        linear_count = std::max(1, (int)((float)steps * frac));
    } else {
        linear_count = std::max(1, std::min(linear_steps_count, steps));
    }

    std::vector<float> raw;
    raw.reserve(steps + 1);

    for (int i = 0; i < linear_count; ++i)
        raw.push_back((float)i * threshold / (float)std::max(1, linear_count));

    int quad_steps = steps - linear_count;
    if (quad_steps > 0) {
        float diff = (float)linear_count - threshold * (float)steps;
        float qs2  = (float)(quad_steps * quad_steps);
        float a    = diff / ((float)linear_count * qs2);
        float b    = threshold / (float)linear_count - 2.0f * diff / qs2;
        float c    = a * (float)(linear_count * linear_count);
        for (int i = linear_count; i < steps; ++i) {
            float fi = (float)i;
            raw.push_back(a * fi * fi + b * fi + c);
        }
    }
    raw.push_back(1.0f);  // terminal

    std::vector<float> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i)
        out[i] = (1.0f - raw[i]) * s_max;
    return out;
}

// ── 10. DDIM uniform ────────────────────────────────────────────────────────
// Timesteps mapped uniformly 1000→0; sigma via sqrt(t/T).
// Descending: out[0] = s_max, out[steps] = s_min.
inline std::vector<float> ddim_uniform(int steps, float s_min, float s_max) {
    std::vector<float> out(steps + 1);
    float max_ts = 1000.0f;
    float step   = max_ts / (float)steps;
    for (int i = 0; i <= steps; ++i) {
        float ts = max_ts - (float)i * step;
        out[i]   = s_min + (s_max - s_min) * std::sqrt(ts / max_ts);
    }
    out[0]     = s_max;
    out[steps] = s_min;
    return out;
}

// ── 11. SGM uniform ─────────────────────────────────────────────────────────
// sigma[i] = s_min + (s_max − s_min) * (999−i*999/steps) / 999
inline std::vector<float> sgm_uniform(int steps, float s_min, float s_max) {
    std::vector<float> out(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        float t = (float)i / (float)steps;
        out[i]  = s_min + (s_max - s_min) * (1.0f - t);
    }
    out[0]     = s_max;
    out[steps] = s_min;
    return out;
}

// ── 12. Blended (Karras + linear) ───────────────────────────────────────────
inline std::vector<float> blended_curves(int steps, float s_min, float s_max,
                                          float rho, float blend) {
    auto k  = karras(steps, s_min, s_max, rho);
    auto l  = adaptive_linear(steps, s_min, s_max);
    std::vector<float> out(steps + 1);
    for (int i = 0; i <= steps; ++i)
        out[i] = (1.0f - blend) * k[i] + blend * l[i];
    return out;
}

// ── 13. Variance preserving (log-space interpolation) ───────────────────────
// sigma[i] = exp(t*log(s_min) + (1−t)*log(s_max))   t = i/steps
inline std::vector<float> variance_preserving(int steps, float s_min, float s_max) {
    std::vector<float> out(steps + 1);
    float log_min = std::log(std::max(s_min, 1e-9f));
    float log_max = std::log(std::max(s_max, 1e-9f));
    for (int i = 0; i <= steps; ++i) {
        float t  = (float)i / (float)steps;
        out[i]   = std::exp(t * log_min + (1.0f - t) * log_max);
    }
    out[0]     = s_max;
    out[steps] = s_min;
    return out;
}

// ── 14. KL-optimal (arctan spacing) ─────────────────────────────────────────
// sigmas[i] = tan(adj * atan(s_min) + (1−adj) * atan(s_max))
// adj = i / (steps−1) for i in [0, steps−1]; sigmas[steps] = 0.
inline std::vector<float> kl_optimal(int steps, float s_min, float s_max) {
    std::vector<float> out(steps + 1, 0.0f);
    float atan_min = std::atan(s_min);
    float atan_max = std::atan(s_max);
    for (int i = 0; i < steps; ++i) {
        float t  = (steps > 1) ? (float)i / (float)(steps - 1) : 0.0f;
        out[i]   = std::tan(t * atan_min + (1.0f - t) * atan_max);
    }
    out[steps] = 0.0f;
    return out;
}

}  // namespace detail


// ─────────────────────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Generate a base sigma schedule.
 *
 * @param steps   Number of active sampling steps.
 * @param mode    Schedule name (see list below).
 * @param s_min   Minimum sigma (terminal active sigma; e.g. 0.006).
 * @param s_max   Maximum sigma (initial sigma; e.g. 1.0).
 * @param p       Tunable parameters (defaults work for most cases).
 * @return        std::vector<float> of length (steps + 1).
 *
 * Supported modes:
 *   "karras_rho"          — Karras et al. power-law rho spacing
 *   "simple"              — smoothstep (cubic Hermite)
 *   "adaptive_linear"     — uniform linear
 *   "exponential"         — exponential decay
 *   "poly" / "polynomial" — power curve
 *   "beta"                — beta distribution curve
 *   "ays"                 — AYS adaptive schedule
 *   "bong_tangent"        — two-phase tangent schedule
 *   "linear_quadratic"    — linear then quadratic phase
 *   "ddim_uniform"        — DDIM-style uniform timestep mapping
 *   "sgm_uniform"         — SGM uniform linear mapping
 *   "blended_curves"      — Karras + linear blend
 *   "variance_preserving" — log-space interpolation
 *   "kl_optimal"          — arctan-based KL-optimal spacing
 */
inline std::vector<float> get_base_schedule(
    int steps, const std::string& mode,
    float s_min, float s_max,
    const ScheduleParams& p = {})
{
    if (steps <= 0)
        throw std::invalid_argument("md_causal: steps must be > 0");

    if (mode == "karras_rho" || mode == "karras")
        return detail::karras(steps, s_min, s_max, p.rho);
    if (mode == "simple")
        return detail::simple(steps, s_min, s_max);
    if (mode == "adaptive_linear" || mode == "linear")
        return detail::adaptive_linear(steps, s_min, s_max);
    if (mode == "exponential")
        return detail::exponential(steps, s_min, s_max);
    if (mode == "poly" || mode == "polynomial")
        return detail::poly(steps, s_min, s_max, p.power);
    if (mode == "beta")
        return detail::beta_sched(steps, s_min, s_max, p.beta_alpha, p.beta_beta);
    if (mode == "ays")
        return detail::ays(steps, s_min, s_max);
    if (mode == "bong_tangent" || mode == "bong")
        return detail::bong(steps, s_min, s_max,
                            p.bong_pivot, p.bong_slope_comp, p.bong_slope_detail);
    if (mode == "linear_quadratic")
        return detail::linear_quadratic(steps, s_max, p.threshold_noise,
                                        p.linear_steps, p.linear_steps_relative);
    if (mode == "ddim_uniform")
        return detail::ddim_uniform(steps, s_min, s_max);
    if (mode == "sgm_uniform")
        return detail::sgm_uniform(steps, s_min, s_max);
    if (mode == "blended_curves" || mode == "blended")
        return detail::blended_curves(steps, s_min, s_max, p.rho, p.blend_factor);
    if (mode == "variance_preserving")
        return detail::variance_preserving(steps, s_min, s_max);
    if (mode == "kl_optimal")
        return detail::kl_optimal(steps, s_min, s_max);

    // Fallback: exponential decay
    return detail::exponential(steps, s_min, s_max);
}


/**
 * @brief Apply LINA (Linear Noise Approximation) time-axis warp in-place.
 *
 * Warps the sampling index via t_warped = t^shift:
 *   shift < 1 : back-loads  steps (more samples at low  σ → detail   bias)
 *   shift > 1 : front-loads steps (more samples at high σ → structure bias)
 *   shift = 1 — identity (no warp)
 *
 * @param sigmas  Vector of length (steps+1). Modified in-place.
 * @param shift   Warp exponent. Typical range: [0.5, 3.0].
 */
inline void apply_lina_warp(std::vector<float>& sigmas, float shift) {
    if (std::abs(shift - 1.0f) < EPSILON)
        return;

    int n = (int)sigmas.size() - 1;  // n = steps
    std::vector<float> warped(sigmas.size());

    for (int i = 0; i <= n; ++i) {
        float t       = (n > 0) ? (float)i / (float)n : 0.0f;
        float t_w     = std::pow(t, shift);
        float raw_idx = t_w * (float)n;
        int   idx_lo  = std::min((int)raw_idx,     n);
        int   idx_hi  = std::min(idx_lo + 1,       n);
        float frac    = raw_idx - (float)idx_lo;
        warped[i]     = sigmas[idx_lo] * (1.0f - frac) + sigmas[idx_hi] * frac;
    }

    warped[0] = sigmas[0];
    warped[n] = sigmas[n];
    sigmas     = std::move(warped);
}


/**
 * @brief Clamp interior sigma values to floor_val; optionally re-enforce
 *        monotonic decay across the full schedule.
 *
 * @param sigmas           Modified in-place.
 * @param floor_val        Minimum allowed interior sigma (0 = disabled).
 * @param enforce_monotonic Re-enforce strict monotonic decrease after clamping.
 */
inline void apply_sigma_floor(std::vector<float>& sigmas,
                               float floor_val,
                               bool enforce_monotonic = true)
{
    if (floor_val <= 0.0f)
        return;

    int n = (int)sigmas.size();
    for (int i = 1; i < n - 1; ++i) {
        if (sigmas[i] < floor_val)
            sigmas[i] = floor_val;
    }

    if (enforce_monotonic) {
        for (int i = 0; i < n - 1; ++i) {
            if (sigmas[i] <= sigmas[i + 1])
                sigmas[i + 1] = std::max(sigmas[i] * MONOTONIC_DECAY,
                                         sigmas[i] - EPSILON);
        }
    }
}

}  // namespace md_causal


// ─────────────────────────────────────────────────────────────────────────────
// Compile-time self-test — define MD_CAUSAL_SELFTEST to enable
// ─────────────────────────────────────────────────────────────────────────────
#ifdef MD_CAUSAL_SELFTEST
#include <cassert>
#include <cstdio>
#include <cstring>

static void md_causal_run_tests() {
    using namespace md_causal;

    const char* modes[] = {
        "karras_rho", "simple", "adaptive_linear", "exponential",
        "poly", "beta", "ays", "bong_tangent", "linear_quadratic",
        "ddim_uniform", "sgm_uniform", "blended_curves",
        "variance_preserving", "kl_optimal",
    };

    ScheduleParams p;
    int            errors = 0;

    for (auto* mode : modes) {
        try {
            auto s = get_base_schedule(20, mode, 0.006f, 1.0f, p);
            assert(s.size() == 21);
            // First sigma should be >= the second-to-last (descending)
            if (s[0] < s[19] - 1e-3f) {
                std::fprintf(stderr, "FAIL %s: ascending (s[0]=%.4f s[19]=%.4f)\n",
                             mode, s[0], s[19]);
                ++errors;
            } else {
                std::fprintf(stdout, "PASS %-25s  s[0]=%.4f  s[-2]=%.4f\n",
                             mode, s[0], s[19]);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL %s: exception: %s\n", mode, e.what());
            ++errors;
        }
    }

    // LINA warp test
    {
        auto s = get_base_schedule(20, "karras_rho", 0.006f, 1.0f);
        float s0 = s[0];
        apply_lina_warp(s, 1.5f);
        assert(s[0] == s0);               // endpoints preserved
        assert((int)s.size() == 21);
    }

    // Floor test
    {
        auto s = get_base_schedule(20, "simple", 0.006f, 1.0f);
        apply_sigma_floor(s, 0.05f, true);
        for (int i = 1; i < 20; ++i)
            assert(s[i] >= 0.05f - 1e-5f);
    }

    if (errors == 0)
        std::puts("\n✅ md_causal_scheduler_core.hpp — all tests passed.");
    else
        std::fprintf(stderr, "\n❌ %d test(s) failed.\n", errors);
}

// To run: compile with -DMD_CAUSAL_SELFTEST and call md_causal_run_tests()
// or use the standalone driver below.
int main() {
    md_causal_run_tests();
    return 0;
}
#endif  // MD_CAUSAL_SELFTEST
