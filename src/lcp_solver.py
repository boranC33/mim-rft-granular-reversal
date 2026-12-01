"""Recompute the coupled two-face backward-Euler contact solution in Fig. 2.

Time, displacement and strip force are scaled by tau_E, L_H and P_0,
respectively. With equal-area strips, P/P_0 is also p/(kappa_ss H).
The reference solution uses the unrejuvenated limit L_y -> infinity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from math import ceil
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import nnls


SOURCE_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "source_data"
FIGURE_2_WORKBOOK = "Source Data Fig2_Solver_Principle.xlsx"

# Reference plate and material scales in SI units.
H, W, LAMBDA, KAPPA, TAU = 0.005, 0.012, 0.10, 4.0e4, 0.10
LH = LAMBDA * H
PRESSURE = KAPPA * H
NSS = W * KAPPA * H**2 / 2
ALPHA, CROSS, RHO, R = 0.65, 0.13, 0.23, 0.55
REFERENCE_STRIPS = 6
V_ADV, V_SLOW, V_FAST = 1.0, 0.5, 1.5  # L_H/tau_E
S_ADV, S_RETURN = 1.5, 1.1  # L_H
SHORT, LONG = 0.12, 5.0  # tau_E
COARSE_DENSITY, FINE_DENSITY = 800, 1600  # steps per tau_E
CONTACT_TOLERANCE = 2e-12


class Material:
    """Dimensionless material on N equal-area midpoint strips per face."""

    def __init__(self, n: int = REFERENCE_STRIPS, eta: float = CROSS,
                 r: float = R, beta: float = 0.0):
        if n < 1 or not (-1 < eta < 1 and 0 < r <= 1 and 0 <= beta <= 1):
            raise ValueError("Expected N >= 1, |eta| < 1, 0 < r <= 1 and 0 <= beta <= 1.")
        self.n, self.eta, self.r, self.beta = n, eta, r, beta
        self.depth = (np.arange(n) + 0.5) / n
        self.length = np.tile(self.depth, 2)
        self.normal = np.repeat([1.0, -1.0], n)
        self.area = W * H / n
        self.force_scale = self.area * PRESSURE
        self.nss_scaled = NSS / self.force_scale

        # Midpoint quadrature keeps the physical correlation length fixed as N changes.
        separation = np.abs(np.subtract.outer(self.depth, self.depth))
        correlation = 1.4 / REFERENCE_STRIPS
        kernel = (REFERENCE_STRIPS / n) * np.exp(-separation / correlation)
        face = (1.0 - RHO) * np.eye(n) + RHO * kernel
        depth_scale = self.depth ** (-0.5 * beta)
        face *= np.outer(depth_scale, depth_scale)
        face *= ALPHA * np.linalg.solve(face, np.ones(n)).mean()
        self.c0 = np.block([[face, -eta * face], [-eta * face, face]])
        self.cinf = self.c0 / r
        self.kbar = float(np.linalg.solve(face, np.ones(n)).mean())
        self.eigmin = float(np.linalg.eigvalsh(self.c0)[0])
        if self.eigmin <= 0 or not np.isclose(self.kbar * ALPHA, 1.0, rtol=0, atol=1e-12):
            raise ValueError("Compliance must be positive definite and preserve face stiffness.")


@dataclass
class State:
    a: np.ndarray  # Plastic contact boundary position.
    y: np.ndarray  # Delayed recovery displacement.
    p: np.ndarray  # Normal strip force.
    g: np.ndarray  # Strip gap.
    x: float  # Signed plate position, positive on advance.


def equilibrium(material: Material) -> State:
    """Initialize two loaded faces at half the steady advancing pressure."""
    p = 0.5 * material.length
    y = (material.cinf - material.c0) @ p
    return State(-material.c0 @ p - y, y, p, np.zeros_like(p), 0.0)


def contact(matrix: np.ndarray, offset: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Solve 0 <= P perpendicular to (matrix @ P + offset) >= 0 for an SPD matrix."""
    active = previous > CONTACT_TOLERANCE
    for _ in range(2 * len(active) + 1):
        p = np.zeros_like(offset)
        if active.any():
            p[active] = np.linalg.solve(matrix[np.ix_(active, active)], -offset[active])
        negative = np.flatnonzero(active & (p < -CONTACT_TOLERANCE))
        if negative.size:
            active[negative[p[negative].argmin()]] = False
            continue
        dual = matrix @ p + offset
        violating = np.flatnonzero(~active & (dual < -CONTACT_TOLERANCE))
        if not violating.size:
            return np.maximum(p, 0.0)
        active[violating[dual[violating].argmin()]] = True

    # The Cholesky factor writes the convex quadratic as a least-squares problem.
    chol = np.linalg.cholesky(matrix)
    return nnls(chol.T, np.linalg.solve(chol, -offset))[0]


@dataclass
class Diagnostics:
    lcp_residual: float = 0.0
    gap_error: float = 0.0
    complementarity: float = 0.0
    negative_work: float = 0.0
    critical_violation: float = 0.0

    def verify(self, tolerance: float = 1e-10) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not np.isfinite(value) or not 0 <= value <= tolerance:
                raise AssertionError(f"{field.name} = {value:.3e}, limit = {tolerance:.3e}")


class Integrator:
    """Fully implicit update with separate loaded-strip and open-strip lengths."""

    def __init__(self, material: Material, length_gap: np.ndarray | None = None):
        self.material = material
        self.length_gap = material.length if length_gap is None else np.asarray(length_gap, dtype=float)
        if (self.length_gap.shape != material.length.shape
                or not np.all(np.isfinite(self.length_gap) & (self.length_gap > 0))):
            raise ValueError("Expected a positive wake length per strip on both faces.")
        self.diagnostics = Diagnostics()
        self._delta_c = material.cinf - material.c0
        self._last_step = None

    def step(self, old: State, dx: float, dt: float) -> State:
        """Advance by signed dx in L_H and positive dt in tau_E."""
        if not np.isfinite(dx) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("A step requires finite signed travel and positive finite time.")
        material = self.material
        if (dx, dt) != self._last_step:
            self._last_step = (dx, dt)
            self._gap_ratio = abs(dx) / self.length_gap
            self._load_coefficient = abs(dx) / (material.length * material.kbar)
            self._advance_increment = abs(dx) * (dx * material.normal > 0) * (1.0 - ALPHA)
            self._delayed_weight = dt * material.r / (1.0 + dt * material.r)
            self._effective = material.c0 + self._delayed_weight * self._delta_c
            self._matrix = self._effective + np.diag(self._load_coefficient)

        x = old.x + dx
        previous_delay = (1.0 - self._delayed_weight) * old.y
        free = old.a - material.normal * x + previous_delay
        offset = free + self._advance_increment
        p = contact(self._matrix, offset, old.p)
        y = previous_delay + self._delayed_weight * (self._delta_c @ p)
        elastic_residual = free + self._effective @ p

        loaded = p > CONTACT_TOLERANCE
        separated = ~loaded & (elastic_residual > 0)
        g = np.where(separated, elastic_residual / (1.0 + self._gap_ratio), 0.0)
        da = np.where(loaded, self._advance_increment + self._load_coefficient * p,
                      np.where(separated, -self._gap_ratio * g, -elastic_residual))
        a = old.a + da

        # At P=g=0 the plastic increment is constrained to [0, b dt].
        critical = ~loaded & ~separated
        checks = self.diagnostics
        if critical.any():
            violation = np.maximum(-da[critical], da[critical] - self._advance_increment[critical])
            checks.critical_violation = max(checks.critical_violation, float(violation.max()))
        dual = self._matrix @ p + offset
        checks.lcp_residual = max(checks.lcp_residual, float(np.max(np.abs(np.minimum(p, dual)))))
        geometric_gap = a + y + material.c0 @ p - material.normal * x
        checks.gap_error = max(checks.gap_error, float(np.max(np.abs(g - geometric_gap))))
        checks.complementarity = max(checks.complementarity, float(np.max(np.abs(g * p))))
        checks.negative_work = max(checks.negative_work, float(np.max(-p * da / dt)))
        return State(a, y, p, g, x)

    def segment(self, old: State, sign_speed: float, duration: float, density: int) -> list[State]:
        """Integrate a constant-speed segment with at least density steps per tau_E."""
        if duration < 0 or density < 1:
            raise ValueError("Expected a nonnegative duration and positive step density.")
        path = [old]
        count = ceil(duration * density)
        if count:
            dt = duration / count
            dx = sign_speed * dt
            for _ in range(count):
                path.append(self.step(path[-1], dx, dt))
        return path


def array_path(states: list[State]) -> tuple[np.ndarray, np.ndarray]:
    """Return reversal travels and strip forces from the supplied path."""
    return np.array([states[0].x - state.x for state in states]), np.array([state.p for state in states])


def face_totals(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    plus, minus = np.split(p, 2, axis=-1)
    return plus.sum(axis=-1), minus.sum(axis=-1)


@dataclass
class Crossing:
    travel: float
    load: float
    moment: float
    center_plus: float
    center_minus: float
    overlap_onset: float
    overlap_end: float


def find_crossing(path: list[State], integrator: Integrator, speed: float) -> Crossing | None:
    """Locate the positive-load balance by re-solving a fractional implicit step."""
    travel, p = array_path(path)
    plus, minus = face_totals(p)
    roots = np.flatnonzero((plus[:-1] > minus[:-1]) & (plus[1:] <= minus[1:]))
    if not roots.size:
        return None
    if roots.size != 1:
        raise AssertionError(f"Expected a unique face-load crossing, got {roots.size}.")
    index = int(roots[0])
    low, high = 0.0, float(travel[index + 1] - travel[index])
    for _ in range(44):
        ds = 0.5 * (low + high)
        trial = integrator.step(path[index], -ds, ds / speed)
        n_plus, n_minus = face_totals(trial.p)
        if n_plus > n_minus:
            low = ds
        else:
            high = ds
    ds = 0.5 * (low + high)
    equal = integrator.step(path[index], -ds, ds / speed)
    n_plus, n_minus = face_totals(equal.p)
    # Classify a balance reached at loss of all contact as no co-loading.
    if min(n_plus, n_minus) <= 1e-7:
        return None
    np.testing.assert_allclose(n_plus, n_minus, rtol=0, atol=1e-10)
    material = integrator.material
    h_plus = float(material.depth @ equal.p[:material.n] / n_plus)
    h_minus = float(material.depth @ equal.p[material.n:] / n_minus)
    moment = float(n_plus * (h_plus - h_minus) / material.nss_scaled)
    direct_moment = ((material.depth + 0.5) @ (equal.p[:material.n] - equal.p[material.n:])) / material.nss_scaled
    np.testing.assert_allclose(moment, direct_moment, rtol=0, atol=1e-12)

    both = np.flatnonzero((plus > 1e-9) & (minus > 1e-9))
    overlap_start = overlap_end = float(travel[index] + ds)
    if both.size:
        first, last = int(both[0]), int(both[-1])
        overlap_start = 0.5 * (travel[max(0, first - 1)] + travel[first])
        overlap_end = 0.5 * (travel[last] + travel[min(len(travel) - 1, last + 1)])
    return Crossing(float(travel[index] + ds), float(n_plus / material.nss_scaled), moment,
                    h_plus, h_minus, float(overlap_start), float(overlap_end))


def reversal_cycle(material: Material, *, length_gap: np.ndarray | None = None,
                   advance: float = S_ADV, hold: float = SHORT, speed: float = V_FAST,
                   reversal: float = S_RETURN, density: int = FINE_DENSITY
                   ) -> tuple[Integrator, list[State]]:
    integrator = Integrator(material, length_gap)
    advanced = integrator.segment(equilibrium(material), V_ADV, advance / V_ADV, density)[-1]
    held = integrator.segment(advanced, 0.0, hold, density)[-1]
    return integrator, integrator.segment(held, -speed, reversal / speed, density)


def verify_source_data(workbook_path: Path, material: Material,
                       path: list[State], crossing: Crossing) -> None:
    """Compare the recomputed matrix, pressure and gap histories with Fig. 2 Source Data."""
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        matrix = np.array([row[1:] for row in list(workbook["Panel_b_C0_Matrix"].values)[1:]])
        eigvals = [row[1] for row in list(workbook["Panel_b_Eigenvalues"].values)[1:]]
        strip_rows = np.array(list(workbook["Panel_d_Strip_History"].values)[1:], dtype=float)
        face_rows = list(workbook["Panel_d_Face_Loads_Invariants"].values)[1:]
    finally:
        workbook.close()
    np.testing.assert_allclose(material.c0, matrix, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.eigvalsh(material.c0), eigvals, rtol=0, atol=1e-12)

    travel, p = array_path(path)
    g = np.array([state.g for state in path])
    np.testing.assert_allclose(strip_rows[:, 0], np.linspace(0, 1, 201), rtol=0, atol=1e-12)
    strip_values = np.column_stack([np.interp(strip_rows[:, 0], travel, column)
                                    for column in np.column_stack((p, g)).T])
    np.testing.assert_allclose(strip_values, strip_rows[:, 1:], rtol=0, atol=1e-11)
    loads = np.array([row for row in face_rows if isinstance(row[0], (int, float))])
    np.testing.assert_allclose(loads[:, 0], strip_rows[:, 0], rtol=0, atol=1e-12)
    face_values = np.column_stack([np.interp(loads[:, 0], travel, total / material.nss_scaled)
                                   for total in face_totals(p)])
    np.testing.assert_allclose(face_values, loads[:, 1:], rtol=0, atol=1e-11)
    reference = {row[0]: row[1] for row in face_rows if isinstance(row[0], str)}
    measures = {
        "co_loading_onset_s_over_LH": crossing.overlap_onset,
        "co_loading_end_s_over_LH": crossing.overlap_end,
        "equal_load_crossing_s_over_LH": crossing.travel,
        "equal_load_N_over_Nss": crossing.load,
        "normal_moment_My_over_NssH": crossing.moment,
    }
    for key, value in measures.items():
        np.testing.assert_allclose(value, reference[key], rtol=0, atol=1e-11, err_msg=key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data-dir", type=Path, default=SOURCE_DATA_DIR,
                        help="Directory containing the Fig. 2 Source Data workbook.")
    args = parser.parse_args()
    workbook_path = args.source_data_dir / FIGURE_2_WORKBOOK
    if not workbook_path.is_file():
        parser.error(f"Source Data workbook is missing: {workbook_path}")

    material = Material()
    integrator, path = reversal_cycle(material)
    fine = find_crossing(path, integrator, V_FAST)
    coarse_integration, coarse_path = reversal_cycle(material, density=COARSE_DENSITY)
    coarse = find_crossing(coarse_path, coarse_integration, V_FAST)
    if fine is None or coarse is None:
        raise AssertionError("The baseline must have a positive-load balance on both time grids.")
    integrator.diagnostics.verify()
    coarse_integration.diagnostics.verify()
    np.testing.assert_allclose(fine.travel, 0.294, rtol=0, atol=0.0005)
    np.testing.assert_allclose(fine.moment, 0.0407, rtol=0, atol=0.00005)
    np.testing.assert_array_less([abs(fine.travel - coarse.travel), abs(fine.moment - coarse.moment)],
                                 [3.3e-4, 1.1e-4])
    verify_source_data(workbook_path, material, path, fine)

    print(f"Fig. 2 | {2 * material.n} strips | minimum scaled compliance eigenvalue {material.eigmin:.6f}")
    print(f"Equal-load crossing s*/L_H = {fine.travel:.9f}, N/N_ss = {fine.load:.9f}")
    print(f"Centers of pressure h_+/H = {fine.center_plus:.6f}, h_-/H = {fine.center_minus:.6f}")
    print(f"M_y,n/(N_ss H) = {fine.moment:+.9f}")
    print(f"Co-loading interval s/L_H = {fine.overlap_onset:.6f} to {fine.overlap_end:.6f}")
    print(f"Maximum LCP residual {integrator.diagnostics.lcp_residual:.2e}, "
          f"gap reconstruction error {integrator.diagnostics.gap_error:.2e}")
    print("PASS: matrix, eigenvalues, strip and face histories, and crossing match Fig. 2 Source Data.")


if __name__ == "__main__":
    main()
