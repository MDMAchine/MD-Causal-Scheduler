# SPDX-License-Identifier: GPL-3.0-or-later
"""Range and monotonicity checks for the bong_tangent schedule.

Run directly:   python tests/test_bong_tangent.py
Or with pytest: pytest tests/test_bong_tangent.py

Only the pure-math core is imported (it needs torch, nothing from ComfyUI).
Set BONG_CORE_PATH to test another copy of md_causal_scheduler_core.py.
"""

import importlib.util
import math
import os
import sys

STEPS = 30
S_MAX = 1.0
S_MIN = 0.006
TOL = 1e-6

# (pivot, slope_comp, slope_detail), same values as the node's bong presets.
PRESETS = {
    "composition_focus": (0.7, 1.5, 0.5),
    "balanced":          (0.5, 1.2, 0.8),
    "detail_focus":      (0.3, 0.8, 1.2),
}
SLOPES = (1.0, 1.2, 2.0, 4.0)

# Reference values for slope 1.0 (pivot 0.5, 30 steps), which never reached
# the tangent singularity. The fix must leave them as they were.
SLOPE_1_REFERENCE = {0: 1.0, 7: 0.9546143, 14: 0.5, 22: 0.4551589, 29: 0.006}


def _load_core():
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "core", "md_causal_scheduler_core.py")
    path = os.path.abspath(os.environ.get("BONG_CORE_PATH", default))
    spec = importlib.util.spec_from_file_location("_bong_core_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def _cases():
    cases = []
    for name, (pivot, comp, det) in PRESETS.items():
        cases.append(("preset " + name, pivot, comp, det))
    for s in SLOPES:
        cases.append(("slope %.1f both" % s, 0.5, s, s))
    for s in SLOPES:
        cases.append(("slope %.1f comp only" % s, 0.5, s, 0.8))
        cases.append(("slope %.1f detail only" % s, 0.5, 0.8, s))
    return cases


def _schedule(core, pivot, comp, det, steps=STEPS):
    out = core.get_base_schedule(
        steps, "bong_tangent", S_MIN, S_MAX, "cpu",
        bong_pivot=pivot, bong_slope_comp=comp, bong_slope_detail=det,
    )
    return [float(v) for v in out]


def _check(vals):
    """Return a list of problems (empty when the schedule is sound)."""
    problems = []
    active = vals[:-1]
    if not all(math.isfinite(v) for v in vals):
        problems.append("non-finite values")
        return problems
    neg = sum(1 for v in vals if v < 0.0)
    if neg:
        problems.append("%d negative values, min %.6f" % (neg, min(vals)))
    rises = sum(1 for a, b in zip(vals, vals[1:]) if b > a)
    if rises:
        problems.append("%d increasing steps" % rises)
    if abs(vals[0] - S_MAX) > TOL:
        problems.append("first value %.6f is not s_max %.6f" % (vals[0], S_MAX))
    if max(vals) > S_MAX + TOL:
        problems.append("max %.6f above s_max" % max(vals))
    if min(active) < S_MIN - TOL:
        problems.append("active min %.6f below s_min" % min(active))
    # The schedule has to actually travel from s_max down to s_min.
    if active[-1] > S_MIN * 1.5:
        problems.append("last active value %.6f never reaches s_min" % active[-1])
    return problems


def run(verbose=True):
    core, path = _load_core()
    if verbose:
        print("core under test: %s" % path)
        print("steps=%d s_max=%g s_min=%g" % (STEPS, S_MAX, S_MIN))
    failures = []
    for label, pivot, comp, det in _cases():
        vals = _schedule(core, pivot, comp, det)
        neg = sum(1 for v in vals if v < 0.0)
        problems = _check(vals)
        if verbose:
            print("%-26s pivot=%.2f comp=%.2f det=%.2f  min=%10.6f max=%9.6f neg=%2d  %s"
                  % (label, pivot, comp, det, min(vals), max(vals), neg,
                     "ok" if not problems else "FAIL: " + "; ".join(problems)))
        if problems:
            failures.append((label, problems))

    # Whole UI range: slopes 0.1 to 4.0, pivots 0.05 to 0.95, several step counts.
    sweep_bad = 0
    sweep_n = 0
    sweep_min = float("inf")
    for steps in (2, 3, 8, 30, 100):
        for pivot in (0.05, 0.3, 0.5, 0.7, 0.95):
            for ci in range(1, 41, 3):
                for di in range(1, 41, 3):
                    vals = _schedule(core, pivot, ci / 10.0, di / 10.0, steps)
                    sweep_n += 1
                    finite = all(math.isfinite(v) for v in vals)
                    if finite:
                        sweep_min = min(sweep_min, min(vals))
                    rises = any(b > a for a, b in zip(vals, vals[1:]))
                    if (not finite or min(vals) < 0.0 or rises
                            or max(vals) > S_MAX + TOL):
                        sweep_bad += 1
    if verbose:
        print("sweep over UI range: %d schedules, %d bad, lowest value %.6f"
              % (sweep_n, sweep_bad, sweep_min))
    if sweep_bad:
        failures.append(("sweep", ["%d of %d schedules bad" % (sweep_bad, sweep_n)]))

    # Slope 1.0 was always safe and must keep its values.
    vals = _schedule(core, 0.5, 1.0, 1.0)
    worst = max(abs(vals[i] - ref) for i, ref in SLOPE_1_REFERENCE.items())
    if verbose:
        print("slope 1.0 reference: worst deviation %.2e" % worst)
    if worst > 1e-5:
        failures.append(("slope 1.0 reference", ["deviation %.2e" % worst]))
    return failures


def test_bong_tangent_is_non_negative_and_monotone():
    failures = run(verbose=True)
    assert not failures, failures


if __name__ == "__main__":
    fails = run(verbose=True)
    if fails:
        print("RESULT: FAIL (%d cases)" % len(fails))
        sys.exit(1)
    print("RESULT: PASS")
