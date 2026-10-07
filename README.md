![MD Causal Scheduler](assets/md_causal_header_animated.svg)

# MD Causal Scheduler
### LINA Time Warping + 14 Base Curve Modes
**Compositional sigma scheduler for diffusion models, audio, image, and video.**

*Alexander Allan (MDMAchine) · A&E Concepts · GPL v3*

---

## What Is MD Causal Scheduler?

Diffusion sigma schedulers conflate two design choices into one: *which noise curve* to use, and *how densely to sample* along that curve. Change the curve and you change the density. There is no independent control over step distribution.

MD Causal Scheduler separates these concerns. A library of 14 base schedule modes defines the noise trajectory. LINA (the time-axis warp engine) then redistributes where sampling steps land along that trajectory, without altering its shape. The result is a two-axis control surface: pick any curve, tune any distribution, compose freely.

**Intended for:** ACE-Step 2.6B audio, FLUX, SDXL, SD 1.5, Wan video  
**Deployment:** ComfyUI node · C++ header-only · Lua plugin (HOT-Step)  
**License:** GPL v3 · Commercial dual-license: contact A&E Concepts

---

## Architecture

```
model.sigma_min / sigma_max
         │
         ▼
┌────────────────────┐
│   Base Schedule    │  ← 14 modes: karras, bong, ays, beta, lin-quad, …
└─────────┬──────────┘
          │  (steps+1) sigma tensor
          ▼
┌────────────────────┐
│    LINA Warp       │  ← t_warped = t^λ    (λ ≠ 1.0)
└─────────┬──────────┘
     ┌────┴────┐
     │ split?  │
     │  A ─┬─ B│  ← two independent curves joined at split_pct
     └────┴────┘
          │
┌────────────────────┐
│   Sigma Floor      │  ← clamp interior σ, re-enforce monotonic
└─────────┬──────────┘
          ▼
      SIGMAS out
```

### LINA Time-Axis Warp

The core contribution. After any base schedule is computed, LINA applies a power-law reparameterization to the sampling time index:

```
t̃ = t^λ    →    j = t̃ × N    →    σ̃ = lerp(σ[⌊j⌋], σ[⌈j⌉], frac(j))
```

`λ < 1`: concave warp, back-loads steps, **detail / texture bias** (more evaluations at low σ)  
`λ = 1`: identity, no redistribution  
`λ > 1`: convex warp, front-loads steps, **structure / coherence bias** (more evaluations at high σ)

Computationally free: N interpolations only, zero additional model evaluations.

### Base Schedule Modes (14)

| Family | Modes |
|---|---|
| Power-law | `karras_rho`, `poly`, `exponential`, `variance_preserving` |
| Smoothed-linear | `simple`, `adaptive_linear`, `sgm_uniform`, `ddim_uniform` |
| Distribution-based | `beta`, `ays`, `kl_optimal` |
| Composite / hybrid | `blended_curves`, `bong_tangent`, `linear_quadratic` |

`bong_tangent` uses a two-phase tangent warp with independent slope parameters for the compression and detail phases, joined at a configurable pivot point. It is the primary recommendation for audio transient content.

### Split Schedule Architecture

Two independent base schedules joined at a configurable split point:

```
σ_A = BaseSchedule(⌊N×p⌋,   mode_A, σ_junction, σ_max)
σ_B = BaseSchedule(N−⌊N×p⌋, mode_B, σ_min,      σ_junction)
σ_full = [σ_A[:-1], σ_B]
```

LINA is applied to each half independently. Sigma floor can be restricted to Mode A only. Most useful when coarse structure and fine detail call for different curve shapes, as in multi-element audio mixes and complex image compositions.

---

## Suggested Starting Parameters

These are the author's starting points from informal use, not measured results. This repository contains no test suite, benchmark data or sample outputs.

### 25-step ddim_uniform (primary recommendation)

| Parameter | Value | Notes |
|---|---|---|
| `mode` | `karras_rho` | General default |
| `causal_shift` | 1.2 to 1.5 | Structure bias range |
| `rho` | 7.0 | EDM default |
| `min_sigma_floor` | 0.0 | Disabled unless artifacts observed |
| `split_schedule` | false | Enable for mixed content |
| `denoise_mode` | Hybrid | Suggested default |
| `low_denoise_color_fix` | 0.0 | Enable at denoise < 0.4 |

### By Content Type

| Content | Mode | LINA λ | Notes |
|---|---|---|---|
| Vocals, coherent | `karras_rho` ρ=3.0 | 1.2 | Low rho preserves formant structure |
| Drums, transient | `bong_tangent` detail_focus | 0.9 | Back-load for attack precision |
| Full mix | `ays` | 1.0 | Natural density for mixed content |
| Ambient / long-form | `poly` p=2.5 | 1.3 | Wide coverage |
| Image: photorealistic | `karras_rho` ρ=7.0 | 1.0 to 1.3 | EDM default |
| Image: stylized | `simple` | 1.0 | Smoothstep avoids abrupt transitions |
| Video: smooth motion | `ays` | 1.5 | Temporal consistency bias |
| Video: texture / surface | `linear_quadratic` | 0.8 | Detail preservation |

---

## Author Observations

Informal listening and viewing notes from the author, compared against a polynomial-2.0 schedule. This is not a controlled evaluation.

| LINA λ Range | Observed tendency (author, informal) |
|---|---|
| 0.7 to 0.9 | More steps at low σ. In the author's informal use: sharper texture and transients, less large-scale coherence at extremes |
| 1.0 | Baseline behavior of selected mode |
| 1.1 to 1.5 | More steps at high σ. In the author's informal use: steadier structure, less high-frequency texture variation |
| > 2.0 | In the author's informal use: workable at N > 50, can over-smooth at N < 20 |

Split schedule `karras_rho` to `ays` at 25%: the combination the author uses for multi-element compositions and full-mix audio. The Karras phase covers the first quarter of the steps; AYS covers the remainder.

---

## Deployment

### ComfyUI

```
custom_nodes/MD-Causal-Scheduler/
├── __init__.py
├── core/
│   ├── __init__.py
│   └── md_causal_scheduler_core.py
└── schedulers/
    ├── __init__.py
    └── MD_Causal_Scheduler.py
```

Restart ComfyUI. Three nodes appear under **MD_Nodes/Schedulers**:

| Node | Outputs | Use case |
|---|---|---|
| `MD: Causal Scheduler (Advanced) 📈` | SIGMAS · plot · info JSON | Primary production node |
| `MD: Causal Scheduler (Basic) 📉` | SIGMAS · plot | Quick exploration |
| `MD: Causal Scheduler (Lite) ⚡` | SIGMAS | Pipeline integration |

### C++ (header-only)

```cpp
#include "core/md_causal_scheduler_core.hpp"

md_causal::ScheduleParams p;
p.rho = 7.0f;

auto sigmas = md_causal::get_base_schedule(30, "karras_rho", 0.006f, 1.0f, p);
md_causal::apply_lina_warp(sigmas, 1.5f);   // in-place, zero extra alloc
```

Self-test:
```bash
g++ -std=c++17 -DMD_CAUSAL_SELFTEST -x c++ core/md_causal_scheduler_core.hpp -o test && ./test
```

Intended for use with [HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP) (scragnog) and [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) (serveurperso).

### Lua ([HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP))

Copy `hotstep/md_causal.lua` to your HOT-Step plugins directory. The Python core, ComfyUI nodes and C++ header have 14 modes; the Lua plugin implements 13 of them (`linear_quadratic` is not implemented there). The modes and `lina_shift` appear directly in the HOT-Step parameter UI. The HOT-Step native `shift` parameter (model-level guidance shift) is applied after LINA as an independent transformation.

---

## Files

| File | Description |
|---|---|
| `core/md_causal_scheduler_core.py` | Pure PyTorch math engine, no ComfyUI deps |
| `core/md_causal_scheduler_core.hpp` | C++ header-only port (C++17, stdlib only) |
| `schedulers/MD_Causal_Scheduler.py` | ComfyUI node wrappers (3 variants) |
| `hotstep/md_causal.lua` | HOT-Step / HOT-Step-CPP Lua port |
| `docs/MD_Causal_Scheduler_White_Paper_v2_2.md` | Technical white paper |
| `docs/CommunityGuide.md` | Practical guide, no equations |

---

## Acknowledgments

- **[scragnog / Captain HOT-Step](https://github.com/scragnog/HOT-Step-CPP)**, HOT-Step-CPP maintainer. HOT-Step Lua integration.
- **ComfyUI community**, informal testing and feedback.

---

## License

**GPL v3**, free for open-source use. See [`LICENSE`](LICENSE).

Commercial closed-source integration requires a dual-license commercial exemption. Contact: A&E Concepts on GitHub.

---

## White Paper

Full technical treatment of the LINA time-axis warp, base schedule library, and split schedule architecture:

[`docs/MD_Causal_Scheduler_White_Paper_v2_2.md`](docs/MD_Causal_Scheduler_White_Paper_v2_2.md)

---

*© 2026 Alexander Allan (MDMAchine) · A&E Concepts*
