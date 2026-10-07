# SPDX-License-Identifier: GPL-3.0-or-later
"""Sigma floor checks for the split (two-mode) schedule.

Run directly:   python tests/test_split_floor.py
Or with pytest: pytest tests/test_split_floor.py

floor_mode_a_only False: the floor covers the whole schedule (both parts).
floor_mode_a_only True:  the floor covers the mode A part only.

Only the pure-math core is imported (it needs torch, nothing from ComfyUI).
Set BONG_CORE_PATH to test another copy of md_causal_scheduler_core.py.
"""

import importlib.util
import os
import sys

STEPS = 30
S_MAX = 1.0
S_MIN = 0.006
SPLIT_PCT = 0.5
MODE_A = "karras_rho"
MODE_B = "poly"
# 0.1 only reaches the mode B part; 0.3 reaches into the mode A part as well.
FLOORS = (0.1, 0.3)
SHIFTS = (1.0, 1.2)
# The whole-schedule floor is followed by the core's monotonic pass, which
# breaks ties by 1e-6 per step, so a run of floored steps may sit that far
# under the floor. The mode A only floor has no such pass.
TOL_STEP = 1e-6
TOL_FULL = STEPS * TOL_STEP

GEN_PARAMS = {
    "rho": 7.0, "power": 2.0, "beta_alpha": 0.6, "beta_beta": 0.6,
    "blend_factor": 0.5, "bong_pivot": 0.5, "bong_slope_comp": 1.2,
    "bong_slope_detail": 0.8, "threshold_noise": 0.0025,
    "linear_steps": 10, "linear_steps_relative": False,
}


def _load_core():
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "core", "md_causal_scheduler_core.py")
    path = os.path.abspath(os.environ.get("BONG_CORE_PATH", default))
    spec = importlib.util.spec_from_file_location("_split_core_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def _parts(core, floor, a_only, shift):
    """Return (mode A sigmas, active mode B sigmas) of a split schedule."""
    final, _, _, _ = core.compute_advanced_schedule(
        STEPS, MODE_A, shift, 1.0, "Hybrid (Adaptive Steps)",
        True, MODE_B, SPLIT_PCT, 0.0, GEN_PARAMS, floor, a_only,
        S_MIN, S_MAX, 0.0, "cpu",
    )
    vals = [float(v) for v in final]
    assert len(vals) == STEPS + 1, "expected %d sigmas, got %d" % (STEPS + 1, len(vals))
    split_idx = max(1, min(int(STEPS * SPLIT_PCT), STEPS - 1))
    # The last sigma is the terminal one and is never floored.
    return vals[:split_idx], vals[split_idx:-1]


def run(verbose=True):
    core, path = _load_core()
    if verbose:
        print("core under test: %s" % path)
        print("steps=%d s_max=%g s_min=%g split=%g mode_a=%s mode_b=%s"
              % (STEPS, S_MAX, S_MIN, SPLIT_PCT, MODE_A, MODE_B))
    failures = []
    for floor in FLOORS:
        for shift in SHIFTS:
            for a_only in (False, True):
                part_a, part_b = _parts(core, floor, a_only, shift)
                min_a, min_b = min(part_a), min(part_b)
                problems = []
                if a_only:
                    if min_a < floor - TOL_STEP:
                        problems.append("mode A min %.6f below floor %.3f" % (min_a, floor))
                    # Mode B is left alone here, so it still runs far below the floor.
                    if min_b > floor * 0.5:
                        problems.append("mode B min %.6f was floored, expected well below %.3f"
                                        % (min_b, floor))
                else:
                    if min_a < floor - TOL_FULL:
                        problems.append("mode A min %.6f below floor %.3f" % (min_a, floor))
                    if min_b < floor - TOL_FULL:
                        problems.append("mode B min %.6f below floor %.3f" % (min_b, floor))
                if verbose:
                    print("floor=%.3f shift=%.1f a_only=%-5s  min A=%.6f  min B=%.6f  %s"
                          % (floor, shift, a_only, min_a, min_b,
                             "ok" if not problems else "FAIL: " + "; ".join(problems)))
                if problems:
                    failures.append(("floor %.3f shift %.1f a_only %s" % (floor, shift, a_only),
                                     problems))
    return failures


def test_split_floor_covers_the_selected_parts():
    failures = run(verbose=True)
    assert not failures, "split floor problems: %r" % (failures,)


if __name__ == "__main__":
    bad = run(verbose=True)
    if bad:
        print("\nFAILED: %d case(s)" % len(bad))
        sys.exit(1)
    print("\nAll split floor checks passed.")
