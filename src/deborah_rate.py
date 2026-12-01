"""Reproduce the initial-slope and matched-travel speed comparisons in Fig. 4."""

import argparse
from pathlib import Path
import sys

import numpy as np
from openpyxl import load_workbook

sys.dont_write_bytecode = True
from lcp_solver import (
    FINE_DENSITY,
    LONG,
    SHORT,
    SOURCE_DATA_DIR,
    S_ADV,
    S_RETURN,
    V_ADV,
    V_FAST,
    V_SLOW,
    Integrator,
    Material,
    State,
    array_path,
    equilibrium,
)


WORKBOOK = "Source Data Fig4_Deborah_Rate_Competition.xlsx"
STRIP = 4  # +x midpoint at h/H = 0.75
SPEED_RATIO = V_FAST / V_SLOW
LOAD_TOL = 1e-9


def normalized_slope(hold, deborah, initial_offset):
    """Fast-minus-slow initial slope in units of P_ref/L_p."""
    return initial_offset * (1.0 - 1.0 / SPEED_RATIO) * np.exp(-hold) / deborah


def read_figure(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        return tuple(
            np.asarray(list(workbook[name].iter_rows(min_row=2, values_only=True)), dtype=float)
            for name in ("Fig4a_initial_slopes", "Fig4b_finite_travel")
        )
    finally:
        workbook.close()


def check_analytic_steps(material):
    """Perturb compatible opposite-sign preparations with one implicit step."""
    integrator = Integrator(material)
    length = material.length[STRIP]
    target = 0.75 * material.length
    boundary = -material.cinf @ target
    step = 1e-7
    errors = []
    for offset in (-0.35, 0.35):
        for theta in (0.0, SHORT, 1.0, LONG):
            load = target.copy()
            load[STRIP] += offset * length * np.exp(-theta)
            delay = material.cinf @ target - material.c0 @ load
            np.testing.assert_allclose(boundary + material.c0 @ load + delay, 0, atol=1e-15)
            state = State(boundary, delay, load, np.zeros_like(load), 0.0)
            for deborah in (0.5, 1.0, 2.0):
                slow = deborah * length
                fast = SPEED_RATIO * slow
                p_slow, p_fast = (
                    integrator.step(state, -step, step / speed).p[STRIP] for speed in (slow, fast)
                )
                observed = (p_fast - p_slow) / step
                errors.append(abs(observed - normalized_slope(theta, deborah, offset)))
    integrator.diagnostics.verify()
    return max(errors)


def paired_paths(material):
    integrator = Integrator(material)
    advance = integrator.segment(equilibrium(material), V_ADV, S_ADV / V_ADV, FINE_DENSITY)[-1]
    paths = {}
    for name, hold in (("short", SHORT), ("long", LONG)):
        resting = integrator.segment(advance, 0.0, hold, FINE_DENSITY)[-1]
        paths[name] = tuple(
            integrator.segment(resting, -speed, S_RETURN / speed, FINE_DENSITY)
            for speed in (V_SLOW, V_FAST)
        )
    integrator.diagnostics.verify()
    return paths


def sample_pair(paths, normalized_travel, length):
    sampled = []
    for path in paths:
        travel, force = array_path(path)
        sampled.append(np.interp(normalized_travel, travel / length, force[:, STRIP] / length))
    return sampled[1] - sampled[0]


def initial_slope_difference(state, material):
    active = state.p > LOAD_TOL
    if not active[STRIP]:
        raise ValueError("The representative strip must be loaded at reversal onset")
    target = np.linalg.solve(
        material.cinf[np.ix_(active, active)],
        (material.normal * state.x - state.a)[active],
    )
    residual = state.p[STRIP] - target[np.count_nonzero(active[:STRIP])]
    return residual * (1.0 / V_SLOW - 1.0 / V_FAST)


def positive_to_negative(travel, difference):
    hits = np.flatnonzero((difference[:-1] > 0.0) & (difference[1:] <= 0.0))
    if not hits.size:
        raise ValueError("The positive-to-negative speed crossover is unresolved")
    index = hits[0]
    left, right = difference[index:index + 2]
    return float(travel[index] + (travel[index + 1] - travel[index]) * left / (left - right))


def separation_travels(paths, material):
    """Re-solve inside the first implicit step where the selected strip unloads."""
    integrator = Integrator(material)
    length = material.length[STRIP]
    events = []
    for path, speed in zip(paths, (V_SLOW, V_FAST)):
        travel, load = array_path(path)
        zeros = np.flatnonzero(load[:, STRIP] <= LOAD_TOL)
        if not zeros.size or zeros[0] == 0:
            raise ValueError("The representative strip has no interior unloading event")
        index = int(zeros[0]) - 1
        low, high = 0.0, float(travel[index + 1] - travel[index])
        for _ in range(32):
            ds = 0.5 * (low + high)
            state = integrator.step(path[index], -ds, ds / speed)
            if state.p[STRIP] <= LOAD_TOL:
                high = ds
            else:
                low = ds
        events.append((travel[index] + 0.5 * (low + high)) / length)
    if not events[1] < events[0]:
        raise ValueError("The fast branch must separate before the slow branch")
    return events


def refine_long_onset(resting, material):
    """Use common travel nodes for both speeds in the first 0.009 L_p."""
    peaks_and_crossings = []
    for count in (180, 360, 720):
        grid = np.linspace(0.0, 0.009, count + 1)
        length = material.length[STRIP]
        ds = float(grid[1] * length)
        integrator = Integrator(material)
        states = (resting, resting)
        difference = np.zeros_like(grid)
        for index in range(1, len(grid)):
            states = tuple(
                integrator.step(state, -ds, ds / speed)
                for state, speed in zip(states, (V_SLOW, V_FAST))
            )
            difference[index] = (states[1].p[STRIP] - states[0].p[STRIP]) / length
        integrator.diagnostics.verify()
        peaks_and_crossings.append((count, float(difference.max()), positive_to_negative(grid, difference)))
    return peaks_and_crossings


def relaxation_contrast(paths, material):
    """Integrate the active-zone relaxation slopes to the paired load minimum."""
    length = material.length[STRIP]
    travels = [array_path(path)[0] / length for path in paths]
    common = np.union1d(*travels)
    common = common[common <= min(travel[-1] for travel in travels)]
    minimum = common[sample_pair(paths, common, length).argmin()]
    integrated = []
    for path, travel, speed in zip(paths, travels, (V_SLOW, V_FAST)):
        slopes = np.zeros_like(travel)
        for index, state in enumerate(path):
            active = state.p > LOAD_TOL
            if active[STRIP]:
                target = np.linalg.solve(
                    material.cinf[np.ix_(active, active)],
                    (material.normal * state.x - state.a)[active],
                )
                residual = state.p[STRIP] - target[np.count_nonzero(active[:STRIP])]
                slopes[index] = -residual / speed
        increments = 0.5 * (slopes[:-1] + slopes[1:]) * np.diff(travel)
        integrated.append(np.interp(minimum, travel, np.r_[0.0, np.cumsum(increments)]))
    return integrated[1] - integrated[0]


def check_elastic_rate_independence():
    material = Material(r=1.0)
    integrator = Integrator(material)
    start = integrator.segment(equilibrium(material), V_ADV, S_ADV / V_ADV, FINE_DENSITY)[-1]
    states = (start, start)
    step = S_RETURN / FINE_DENSITY
    for _ in range(FINE_DENSITY):
        states = tuple(
            integrator.step(state, -step, step / speed)
            for state, speed in zip(states, (V_SLOW, V_FAST))
        )
        np.testing.assert_array_equal(states[0].p, states[1].p)
    integrator.diagnostics.verify()


def plot_curves(path, analytic_rows, travel, short, long):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for deborah, color in zip((0.5, 1.0, 2.0), ("#244b70", "#277d83", "#a45b47")):
        for offset, style in ((0.35, "-"), (-0.35, "--")):
            theta = analytic_rows[(analytic_rows[:, 1] == deborah) & (analytic_rows[:, 2] == offset), 0]
            label = f"De = {deborah:g}" if offset > 0 else None
            left.plot(theta, normalized_slope(theta, deborah, offset), style, color=color, label=label)
    left.set(xlabel=r"Hold duration $T_{hold}/\tau_E$", ylabel=r"$L_{p,i}\Delta P_i'(0^+)/P_{ref}$")
    right.plot(travel, short, label="Short hold", color="#244b70")
    right.plot(travel, long, label="Long hold", color="#a45b47")
    right.set(xlabel=r"Reversal travel $s/L_{p,i}$", ylabel=r"$\Delta P_i/P_{ref}$")
    for axis in (left, right):
        axis.axhline(0.0, linewidth=0.6, color="0.55")
        axis.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data-dir", type=Path, default=SOURCE_DATA_DIR)
    parser.add_argument("--plot", type=Path, help="Optional path for the two quantitative curves")
    args = parser.parse_args()

    analytic_rows, figure_rows = read_figure(args.source_data_dir / WORKBOOK)
    theta, deborah, offset, reference = analytic_rows.T
    analytical = normalized_slope(theta, deborah, offset)
    np.testing.assert_allclose(analytical, reference, rtol=2e-12, atol=1e-14)
    print(f"Fig. 4a: {len(reference)} analytical slope values match Source Data (R_V = {SPEED_RATIO:g}).")

    material = Material()
    error = check_analytic_steps(material)
    if error > 1e-5:
        raise ValueError(f"Analytic/implicit-step slope difference too large: {error:.3e}")
    print(f"  Largest paired implicit-step error = {error:.3e}.")

    paths = paired_paths(material)
    length = material.length[STRIP]
    travel, *reference_curves = figure_rows.T
    calculated = [sample_pair(branches, travel, length) for branches in paths.values()]
    np.testing.assert_allclose(calculated, reference_curves, rtol=2e-9, atol=2e-12)
    print(f"Fig. 4b: both finite-travel curves match {len(travel)} Source Data samples.")

    expected = {
        "short": (0.0994, -0.040, 0.466, 0.437, -0.040),
        "long": (0.00076, -0.055, 0.443, 0.402, -0.058),
    }
    for (name, branches), delta in zip(paths.items(), calculated):
        slope = initial_slope_difference(branches[0][0], material)
        slow, fast = separation_travels(branches, material)
        relaxation = relaxation_contrast(branches, material)
        measured = (slope, float(delta.min()), slow, fast, relaxation)
        np.testing.assert_allclose(measured, expected[name], rtol=0, atol=6e-4)
        print(f"  {name.capitalize()} hold: initial slope excess {slope:+.6f}; "
              f"minimum load difference {delta.min():+.6f} P_ref; "
              f"separation (slow, fast) = ({slow:.6f}, {fast:.6f}) L_p; "
              f"integrated relaxation contrast {relaxation:+.6f} P_ref.")

    short, long = calculated
    short_cross = positive_to_negative(travel, short)
    np.testing.assert_allclose(short.max(), 0.0041, rtol=0, atol=3e-5)
    np.testing.assert_allclose(short_cross, 0.18, rtol=0, atol=0.005)
    print(f"  Short-hold positive peak = {short.max():.6f} P_ref; crossover = {short_cross:.6f} L_p.")

    refinements = refine_long_onset(paths["long"][0][0], material)
    np.testing.assert_allclose([row[2] for row in refinements], [0.00146, 0.00149, 0.00150],
                               rtol=0, atol=6e-6)
    if not 0.0 < refinements[-1][1] < 3e-7:
        raise ValueError("Refined long-hold positive lobe is outside the reported bound")
    for count, peak, position in refinements:
        print(f"  Long-hold matched onset ({count} steps): peak {peak:.3e} P_ref; "
              f"crossover {position:.8f} L_p.")
    print("  The Source Data curves use interpolation from separate native time grids.")

    check_elastic_rate_independence()
    print(f"  Elastic control: equal loads across {FINE_DENSITY} paired travel steps.")

    if args.plot:
        plot_curves(args.plot, analytic_rows, travel, short, long)


if __name__ == "__main__":
    main()
