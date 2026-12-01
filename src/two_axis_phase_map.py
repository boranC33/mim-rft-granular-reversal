"""Recompute the coupled two-axis phase map (Fig. 3a) and strip refinement.

The axes are the wake-length depth gradient gamma_L and stiffness stratification
exponent beta. Each cell begins at the prescribed two-face static equilibrium,
advances 3 L_H, holds for 0.12 tau_E and reverses at 1.5 L_H/tau_E. Blank
Source Data cells denote the absence of a positive-load balance.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

sys.dont_write_bytecode = True
from lcp_solver import (
    COARSE_DENSITY,
    FINE_DENSITY,
    SOURCE_DATA_DIR,
    S_ADV,
    S_RETURN,
    V_FAST,
    Crossing,
    Material,
    find_crossing,
    reversal_cycle,
)


FIGURE_3_WORKBOOK = "Source Data Fig3_Unified_Pitching_Couple_Regimes.xlsx"
MEAN_WAKE_LENGTH = 0.5  # L_H
PHASE_ADVANCE = 3.0  # L_H
MESH_SIZES = (6, 12, 24, 48)  # strips per face
MOMENT_SIGN_TOLERANCE = 1e-12


def wake_lengths(material: Material, gamma: float) -> np.ndarray:
    """Return L_g/L_H at the midpoint depths on both faces."""
    if not -1 <= gamma <= 1:
        raise ValueError("The wake-length gradient gamma_L must lie in [-1, 1].")
    face_lengths = MEAN_WAKE_LENGTH * (1 + gamma * (2 * material.depth - 1))
    return np.tile(face_lengths, 2)


def phase_crossing(material: Material, gamma: float, *, density: int = COARSE_DENSITY,
                   advance: float = PHASE_ADVANCE, reversal: float = 1.4
                   ) -> tuple[Crossing | None, float]:
    integration, path = reversal_cycle(material, length_gap=wake_lengths(material, gamma),
                                       density=density, advance=advance, reversal=reversal)
    crossing = find_crossing(path, integration, V_FAST)
    integration.diagnostics.verify()
    return crossing, integration.diagnostics.lcp_residual


def compute_phase_map() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute dimensionless moments on a 21 by 21 mesh, indexed as [gamma, beta]."""
    gamma_values = np.linspace(-1, 1, 21)
    beta_values = np.linspace(0, 1, 21)
    moments = np.full((len(gamma_values), len(beta_values)), np.nan)
    max_lcp_residual = 0.0
    for j, beta in enumerate(beta_values):
        material = Material(beta=float(beta))
        np.testing.assert_array_less(0.228, material.eigmin)
        for i, gamma in enumerate(gamma_values):
            crossing, residual = phase_crossing(material, float(gamma))
            max_lcp_residual = max(max_lcp_residual, residual)
            if crossing is not None:
                moments[i, j] = crossing.moment
    return gamma_values, beta_values, moments, max_lcp_residual


def verify_phase_map(workbook_path: Path, gamma_values: np.ndarray,
                     beta_values: np.ndarray, moments: np.ndarray) -> None:
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        rows = list(workbook["Panel_a_Phase_GammaL_Beta"].values)
    finally:
        workbook.close()
    np.testing.assert_allclose([row[0] for row in rows[1:]], gamma_values, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows[0][1:], beta_values, rtol=0, atol=1e-12)
    reference = np.array([row[1:] for row in rows[1:]], dtype=float)
    np.testing.assert_array_equal(np.isnan(moments), np.isnan(reference))
    np.testing.assert_allclose(moments, reference, rtol=0, atol=1e-10, equal_nan=True)


def require_crossing(crossing: Crossing | None, label: str) -> Crossing:
    if crossing is None:
        raise AssertionError(f"Expected a positive-load balance for {label}.")
    return crossing


def crossing_measures(crossing: Crossing) -> np.ndarray:
    return np.array([crossing.travel, crossing.load, crossing.moment])


def mesh_refinement() -> None:
    """Recompute both positive- and negative-couple references at four resolutions."""
    baseline_rows, open_wake_rows = [], []
    print("N/face   Single-length s*/L_H, N/N_ss, M_y,n/(N_ss H)      "
          "Open-wake s*/L_H, N/N_ss, M_y,n/(N_ss H)", flush=True)
    for n in MESH_SIZES:
        material = Material(n=n)
        integration, path = reversal_cycle(material)
        baseline = require_crossing(find_crossing(path, integration, V_FAST), "single-length baseline")
        integration.diagnostics.verify()
        open_case, open_residual = phase_crossing(Material(n=n, beta=1.0), -1.0,
                                                  density=FINE_DENSITY, reversal=1.0)
        open_case = require_crossing(open_case, "open-wake Regime II")
        np.testing.assert_array_less([integration.diagnostics.lcp_residual, open_residual], 1e-12)
        baseline_rows.append(crossing_measures(baseline))
        open_wake_rows.append(crossing_measures(open_case))
        print(f"{n:>6}   {baseline.travel:.9f}, {baseline.load:.9f}, {baseline.moment:+.9f}             "
              f"{open_case.travel:.9f}, {open_case.load:.9f}, {open_case.moment:+.9f}", flush=True)

    baseline_table = np.array(baseline_rows)
    open_wake_table = np.array(open_wake_rows)
    np.testing.assert_array_less(0, baseline_table[:, 2])
    np.testing.assert_array_less(open_wake_table[:, 2], 0)
    np.testing.assert_allclose(baseline_table[0, 2], 0.0407, rtol=0, atol=0.00005)
    np.testing.assert_allclose(open_wake_table[0, 2], -0.0284, rtol=0, atol=0.00005)
    coarse_limits = [0.0047, 0.0453, 0.0814]
    for table in (baseline_table, open_wake_table):
        relative = np.abs((table[:-1] - table[-1]) / table[-1])
        np.testing.assert_array_less(relative[0], coarse_limits)
        np.testing.assert_array_less(relative[2], 0.0029)


def verify_representatives() -> None:
    material = Material()
    integration, path = reversal_cycle(material)
    reference = require_crossing(find_crossing(path, integration, V_FAST), "single-length baseline")
    equal_length, _ = phase_crossing(material, 1.0, density=FINE_DENSITY,
                                     advance=S_ADV, reversal=S_RETURN)
    equal_length = require_crossing(equal_length, "matched-advance equal-length corner")
    np.testing.assert_allclose(crossing_measures(equal_length), crossing_measures(reference),
                               rtol=0, atol=1e-12)
    confined, _ = phase_crossing(material, 1.0, density=FINE_DENSITY, reversal=1.0)
    confined = require_crossing(confined, "confined-wake Regime I")
    np.testing.assert_allclose(confined.moment, 0.0442, rtol=0, atol=0.00005)
    print(f"Confined-wake Regime I (gamma_L=+1, beta=0), 3 L_H advance: "
          f"s*/L_H = {confined.travel:.9f}, M_y,n/(N_ss H) = {confined.moment:+.9f}", flush=True)
    print(f"Equal-length corner, 1.5 L_H advance: M_y,n/(N_ss H) = {equal_length.moment:+.9f}", flush=True)


def write_grid(path: Path, gamma_values: np.ndarray, beta_values: np.ndarray,
               moments: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gamma_L", "beta", "has_co_loading", "My_normal_over_NssH"])
        for i, gamma in enumerate(gamma_values):
            for j, beta in enumerate(beta_values):
                value = moments[i, j]
                loaded = np.isfinite(value)
                writer.writerow([f"{gamma:.2f}", f"{beta:.2f}", int(loaded), value if loaded else ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data-dir", type=Path, default=SOURCE_DATA_DIR,
                        help="Directory containing the Fig. 3 Source Data workbook.")
    parser.add_argument("--output", type=Path, help="Optional new CSV file for the computed phase map.")
    args = parser.parse_args()

    workbook_path = args.source_data_dir / FIGURE_3_WORKBOOK
    if not workbook_path.is_file():
        parser.error(f"Source Data workbook is missing: {workbook_path}")
    if args.output is not None and args.output.exists():
        parser.error(f"Output CSV already exists: {args.output}")
    print("Fig. 3 | Computing 441 fully implicit coupled trajectories.", flush=True)
    gamma_values, beta_values, moments, residual = compute_phase_map()
    verify_phase_map(workbook_path, gamma_values, beta_values, moments)
    loaded = np.isfinite(moments)
    positive = np.count_nonzero(moments[loaded] > MOMENT_SIGN_TOLERANCE)
    negative = np.count_nonzero(moments[loaded] < -MOMENT_SIGN_TOLERANCE)
    zero = np.count_nonzero(loaded) - positive - negative
    no_co_loading = np.count_nonzero(~loaded)
    # Three Source Data cells encode zero moments as signed roundoff below 1e-18.
    np.testing.assert_array_equal([positive, negative, zero, no_co_loading], [199, 137, 12, 93])
    np.testing.assert_allclose(moments[0, -1], -0.0284, rtol=0, atol=0.00005)
    print(f"Positive {positive}, negative {negative}, zero {zero}, no co-loading {no_co_loading}. "
          f"Zero-moment tolerance {MOMENT_SIGN_TOLERANCE:.0e}. "
          f"Maximum LCP residual {residual:.2e}.", flush=True)
    print(f"Phase-map Regime II (gamma_L=-1, beta=1): M_y,n/(N_ss H) = {moments[0, -1]:+.9f}", flush=True)
    verify_representatives()
    mesh_refinement()
    if args.output is not None:
        write_grid(args.output, gamma_values, beta_values, moments)
        print(f"Wrote {args.output}")
    print("PASS: all 441 map cells match Fig. 3 Source Data and both signs persist across strip refinement.")


if __name__ == "__main__":
    main()
