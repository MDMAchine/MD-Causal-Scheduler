# MD Causal Scheduler — Community Guide

**The practical, no-math guide.**

*MDMAchine · A&E Concepts · v2.1.0*

---

## What Is This?

Most diffusion schedulers force you to choose a single mathematical curve that controls two things at once: *what path* the denoising takes through noise levels, and *how many steps* you spend at each noise level. Change one and you change the other.

MD Causal Scheduler separates those two things:

1. **Pick a curve** — 14 base modes, from Karras to AYS to the custom Bong Tangent.
2. **Pick a shift** — one number (LINA shift) that redistributes where your steps land along that curve, without changing the curve's shape.

That's it. The shift is a separate axis, applied after the curve is built.

---

## The LINA Shift — the One Parameter That Matters Most

| Shift value | Effect | When to use |
|---|---|---|
| **0.7 – 0.9** | Back-load: more steps at low noise → detail/texture bias | Crisp textures, sharp transients (drums), surface detail |
| **1.0** | Identity: no redistribution | Baseline, reference runs |
| **1.1 – 1.5** | Front-load: more steps at high noise → structure/coherence bias | Vocals, composition, long-form content, complex scenes |
| **1.5 – 2.5** | Strong front-load | High step counts (30+), ambient textures, temporal consistency (video) |

**Rule of thumb:** if your output lacks structure or coherence, push shift up. If it lacks fine detail or crispness, push shift down.

---

## Quick-Start Presets

These are the author's starting points from informal use, not measured results. Treat them as a launch pad, not a destination.

### 🎵 Audio (ACE-Step)

| Goal | Mode | Shift | Extra |
|---|---|---|---|
| Vocals, clean and coherent | `karras_rho` | 1.2 | rho = 3.0 |
| Drums, tight transients | `bong_tangent` | 0.9 | preset: detail_focus |
| Full mix, balanced | `ays` | 1.0 | — |
| Ambient, long form | `poly` | 1.3 | power = 2.5 |

### 🖼️ Image

| Goal | Mode | Shift |
|---|---|---|
| FLUX photorealistic | `karras_rho` | 1.0 – 1.2 |
| SDXL stylized / anime | `simple` | 1.0 |
| SD 1.5 general | `poly` | 1.0 |
| Texture / detail emphasis | any | 0.8 – 0.9 |

### 🎬 Video

| Goal | Mode | Shift |
|---|---|---|
| Smooth motion, temporal consistency | `ays` | 1.5 |
| Surface texture, detail | `linear_quadratic` | 0.8 |

---

## Which Node Should I Use?

**MD: Causal Scheduler (Advanced) 📈** — Use this unless you have a reason not to. Full controls plus a live plot showing you exactly what your schedule looks like before you generate.

**MD: Causal Scheduler (Basic) 📉** — Clean version without split schedules or floor controls. Good for quick experiments.

**MD: Causal Scheduler (Lite) ⚡** — Karras + LINA only, no plot. Plug it into a pipeline and forget about it.

---

## The 14 Modes at a Glance

| Mode | Character | Suggested for |
|---|---|---|
| `karras_rho` | Concentrated at low σ | General default |
| `simple` | Smooth S-curve, gentle transitions | Style-sensitive content, anime |
| `poly` | Power-law curve, tunable by exponent | Versatile workhorse |
| `exponential` | Geometric steps, constant ratio | Log-normal noise models |
| `ays` | Natural density, heavy at both ends | Mixed content, full mixes |
| `bong_tangent` | Two-phase tangent, pivot + dual slopes | Audio transients, split content |
| `beta` | Beta distribution shape, α/β control | Fine density tuning |
| `blended_curves` | Karras + linear mix | Dial between theory and linearity |
| `linear_quadratic` | Linear start, quadratic finish | Coarse-to-fine workflows |
| `adaptive_linear` | Pure linear, uniform steps | Reference baseline |
| `ddim_uniform` | DDIM timestep mapping | DDIM-style models |
| `sgm_uniform` | SGM timestep mapping | SGM-style models |
| `variance_preserving` | Log-space linear | VP-SDE models |
| `kl_optimal` | Arctan spacing | Experimental, balanced |

---

## Split Schedule — When and Why

Split schedule runs Mode A for the first X% of steps, then switches to Mode B for the rest.

**When this helps:** when the ideal strategy for "forming big shapes" (high noise) and "refining details" (low noise) are genuinely different. This is common in audio (harmonic structure vs. spectral texture) and in complex image compositions.

**A combo the author uses:** Mode A = `karras_rho`, Mode B = `ays`, split at 25%.
Karras covers the first quarter of the steps; AYS covers the longer remainder.

**Split % tips:**
- 20–30%: short structural phase, long detail phase. Good for content where detail is the priority.
- 40–60%: even split. Good for balanced content.
- 60–75%: long structural phase. Good for complex compositions that tend to fall apart.

---

## Sigma Floor — When You Need It

The sigma floor prevents any mid-schedule sigma from dropping below a set value. Most of the time you don't need it. Use it when:

- You're seeing flat, washed-out mid-generation frames in video
- A LINA warp is producing a plateau region (sigmas converging) at low step counts
- You're using split schedule and the junction between A and B produces an anomalous dip

Start with `0.005` and increase in small steps until the artifact disappears. Values above `0.05` will noticeably constrain the schedule.

---

## Denoise Modes

| Mode | What it does | Suggested for |
|---|---|---|
| **Hybrid** | Scales step count by denoise factor | Most img2img workflows |
| **Subtractive** | Slices the end off the full schedule | Consistent step density at any strength |
| **Replaced** | Full step count in the truncated sigma range | Low denoise (<0.4) |

If you're doing img2img and unsure: start with **Hybrid**. Switch to **Replaced** if color or structure looks off at low denoise values.

---

## Troubleshooting

Suggestions from the author's informal use; none are measured.

**Output is too smooth / lacks detail:** Decrease shift (try 0.85), or switch to `bong_tangent` with `detail_focus` preset.

**Output lacks coherence / falls apart compositionally:** Increase shift (try 1.3–1.5), or switch Mode A to `karras_rho` with rho = 7.

**Color looks wrong at low denoise:** Enable **low_denoise_color_fix** and set to 0.1–0.3.

**Schedule plot shows a flat region:** Lower LINA shift or enable sigma floor at 0.005.

**Audio has timing drift / rhythm falls apart:** Use `bong_tangent` with `composition_focus` preset and shift 1.1–1.3.

**Audio has muddy low end:** Use split schedule with `karras_rho` for Mode A (25%) and `ays` for Mode B (75%).

---

## The Info Output

The Advanced node outputs a JSON string on its third output pin. It contains the actual sigma range, step counts, and active parameters — useful for logging runs or comparing configurations:

```json
{
  "mode": "karras_rho",
  "causal_shift": 1.2,
  "steps": 30,
  "final_steps": 30,
  "sigma_range": {
    "start": 1.0,
    "end": 0.006,
    "span": 0.994
  }
}
```

Connect it to a **Show Text** node to keep a log of what you used for a given generation.

---

## C++ / HOT-Step Users

The same math is available as a single-file C++ header (`core/md_causal_scheduler_core.hpp`) and as a HOT-Step Lua plugin (`hotstep/md_causal.lua`). See the main README for integration instructions.

The Python core, ComfyUI nodes and C++ header have 14 modes; the Lua plugin implements 13 of them (`linear_quadratic` is not implemented there). The modes and the LINA shift appear directly in HOT-Step's parameter UI.

---

*© 2026 Alexander Allan (MDMAchine) · A&E Concepts · GPL v3*  
*https://github.com/MDMAchine/MD-Causal-Scheduler*
