"""Implicit 12-strip contact integration for the fixed-parameter evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isinf

import numpy as np

from lcp_solver import CONTACT_TOLERANCE as TOL, State, contact


STRIPS = 6
DEPTH = (np.arange(STRIPS) + 0.5) / STRIPS
LENGTH = np.tile(DEPTH, 2)
NORMAL = np.repeat([1.0, -1.0], STRIPS)
H_MM = 5.0
W_MM = 12.0
STRIP_AREA_M2 = W_MM * H_MM / (STRIPS * 1e6)
MOMENT_ARMS_MM = 2.5 + H_MM * DEPTH
ZERO, LOW, PINNED, HIGH = range(4)


@dataclass
class Prediction:
    time_s: np.ndarray
    position_mm: np.ndarray
    strips_mn: np.ndarray
    gaps_mm: np.ndarray | None

    def sample_strips(self, time_s: np.ndarray) -> np.ndarray:
        """Interpolate each strip to the observation clock before reduction."""
        end = self.time_s[-1]
        times = np.where((time_s > end) & (time_s <= end + 4e-6), end, time_s)
        return np.column_stack([np.interp(times, self.time_s, force, left=np.nan, right=np.nan)
                                for force in self.strips_mn.T])

    def sample(self, time_s: np.ndarray) -> np.ndarray:
        return resultants(self.sample_strips(time_s))


def resultants(strips_mn: np.ndarray) -> np.ndarray:
    """Return N+, N- and embedded pitching moment in mN and uN m."""
    plus, minus = strips_mn[:, :STRIPS], strips_mn[:, STRIPS:]
    return np.column_stack((plus.sum(axis=1), minus.sum(axis=1), (plus - minus) @ MOMENT_ARMS_MM))


def command_path(protocol, start_s: float, max_step_s: float):
    """Sample piecewise linear velocities, keeping every phase boundary."""
    segments = protocol["segments"]
    marks = [start_s, protocol["duration_s"], *protocol["phase_transition_s"]]
    marks.extend(t for segment in segments for t in segment[:2])
    bounds = np.unique(np.round(marks, 12))
    time_s = np.concatenate([np.linspace(a, b, max(1, int(np.ceil((b - a) / max_step_s))) + 1)[:-1]
                             for a, b in zip(bounds[:-1], bounds[1:])] + [bounds[-1:]])
    x = np.full_like(time_s, segments[0][2])
    v = np.zeros_like(x)
    for ta, tb, xa, xb, va, vb in segments:
        inside = (time_s >= ta) & (time_s < tb)
        elapsed = time_s[inside] - ta
        acceleration = (vb - va) / (tb - ta)
        x[inside] = xa + va * elapsed + 0.5 * acceleration * elapsed**2
        v[inside] = va + acceleration * elapsed
        x[time_s >= tb] = xb
    return time_s, x, v


def compliance(alpha: float, beta: float, eta: float) -> np.ndarray:
    # Signed reciprocal off-face compliance and depth-weighted same-face kernel.
    indices = np.arange(STRIPS)
    rho = 0.23
    base = (1 - rho) * np.eye(STRIPS) + rho * np.exp(-abs(np.subtract.outer(indices, indices)) / 1.4)
    weight = DEPTH ** (-0.5 * beta)
    face = np.outer(weight, weight) * base
    scale = np.linalg.solve(face, np.ones(STRIPS)).mean() / (1.0 / alpha)
    c0 = scale * np.block([[face, -eta * face], [-eta * face, face]])
    if np.linalg.eigvalsh(c0)[0] <= 0:
        raise ValueError("The strip compliance must be positive definite")
    return c0


def threshold_contact(matrix, offset, b_low, k_low, b_high, k_high, pressure, previous):
    """Solve the monotone pressure-threshold graph, including its vertical segment."""
    status = np.where(previous > TOL, LOW, ZERO)
    status[abs(previous - pressure) <= TOL] = PINNED
    status[previous > pressure + TOL] = HIGH
    for _ in range(3 * len(previous) + 1):
        pin, high, low, zero = (status == value for value in (PINNED, HIGH, LOW, ZERO))
        solve = low | high
        p = np.zeros_like(previous)
        p[pin] = pressure[pin]
        if solve.any():
            b = np.where(high, b_high, b_low)
            k = np.where(high, k_high, k_low)
            selected = matrix[np.ix_(solve, solve)]
            np.fill_diagonal(selected, np.diag(selected) + k[solve])
            rhs = offset[solve] + b[solve]
            if pin.any():
                rhs = rhs + matrix[np.ix_(solve, pin)] @ p[pin]
            p[solve] = np.linalg.solve(selected, -rhs)
        residual = matrix @ p + offset
        w_low = residual + b_low + k_low * p
        w_high = residual + b_high + k_high * p
        violations = np.maximum.reduce((np.where(zero, -w_low, -np.inf), np.where(low, -p, -np.inf),
                                        np.where(low, p - pressure, -np.inf), np.where(pin, w_low, -np.inf),
                                        np.where(pin, -w_high, -np.inf), np.where(high, pressure - p, -np.inf)))
        i = int(violations.argmax())
        if violations[i] <= TOL:
            return np.maximum(p, 0.0), pin, high
        if zero[i]:
            status[i] = LOW
        elif low[i]:
            status[i] = ZERO if p[i] < 0 else PINNED
        elif pin[i]:
            status[i] = LOW if w_low[i] > TOL else HIGH
        else:
            status[i] = PINNED

    # Coordinate minimization of the same convex potential if a pivot cycle occurs.
    p = np.maximum(previous, 0.0)
    diagonal = np.diag(matrix)
    for _ in range(400):
        old = p.copy()
        for i in range(len(p)):
            linear = offset[i] + matrix[i] @ p - diagonal[i] * p[i]
            trial = -(linear + b_low[i]) / (diagonal[i] + k_low[i])
            if trial > pressure[i]:
                trial = max(pressure[i], -(linear + b_high[i]) / (diagonal[i] + k_high[i]))
            p[i] = max(0.0, trial)
        if np.max(abs(p - old)) <= TOL / 8:
            break
    else:
        raise RuntimeError("Pressure-threshold contact solver did not converge")
    pin = abs(p - pressure) <= TOL
    p[pin] = pressure[pin]
    high = p > pressure + TOL
    residual = matrix @ p + offset
    w_low = residual + b_low + k_low * p
    w_high = residual + b_high + k_high * p
    error = max(np.max(-w_low[p == 0], initial=0), np.max(abs(w_low[(p > 0) & ~pin & ~high]), initial=0),
                np.max(abs(w_high[high]), initial=0), np.max(w_low[pin], initial=0), np.max(-w_high[pin], initial=0))
    if error > 20 * TOL:
        raise RuntimeError(f"Pressure-threshold contact residual {error:.6g}")
    return p, pin, high


class TwoFaceIntegrator:
    """Implicit updates with separate loading, gap and flow-memory lengths."""

    def __init__(self, parameters, variant):
        self.tau = parameters["tau_E_s"]
        self.r = parameters["r_E"]
        self.lh = parameters["lambda_s"] * H_MM
        self.force_scale = parameters["kappa_ss_Pa_per_m"] * (H_MM / 1000) * STRIP_AREA_M2 * 1000
        self.alpha = parameters["kappa_ss_Pa_per_m"] / (parameters["Kbar_Pa_per_m"] * parameters["lambda_s"])
        self.kbar = 1.0 / self.alpha
        beta = 0.0 if variant == "single_length" else parameters["beta"]
        self.c0 = compliance(self.alpha, beta, parameters["eta"])
        self.delta = self.c0 / self.r - self.c0
        if "wake_mm" in parameters:
            self.lg = np.tile(parameters["wake_mm"], 2) / self.lh
        elif variant == "single_length":
            self.lg = LENGTH
        else:
            self.lg = np.tile(parameters["L_g_bar_mm"] / self.lh *
                              (1 + parameters["gamma_L"] * (2 * DEPTH - 1)), 2)
        self.ly = parameters.get("Ly_mm", inf) / self.lh
        self.retention = parameters.get("retreat_law") == "threshold"
        self.load_k = 1.0 / (self.kbar * LENGTH)
        self.gap_k = 1.0 / self.lg
        self.legacy_update = isinf(self.ly) and not self.retention
        if self.retention:
            self.phi = parameters["phi_r"]
            self.recede_k = 1.0 / (self.kbar * parameters["Lr_mm"] / self.lh)
            self.pressure = parameters["psi_act"] * LENGTH
            if np.min(self.phi + self.pressure * (self.load_k - self.recede_k)) < -TOL:
                raise ValueError("The contact-retention threshold graph must be monotone")
        p = np.asarray(parameters["initial_P_mN"]) / self.force_scale
        g = np.asarray(parameters["initial_g_mm"]) / self.lh
        y = self.delta @ p
        self.initial = State(g - self.c0 @ p - y, y, p, g, 0.0)

    def step(self, old: State, dx: float, dt: float) -> State:
        ds = abs(dx)
        strain = dt * self.r
        if ds == 0.0 or isinf(self.ly):
            u = strain / (1.0 + strain)
            q = 1.0 - u
        else:
            denominator = 1.0 + strain + ds / self.ly
            u, q = strain / denominator, 1.0 / denominator
        x = old.x + dx
        free = old.a - NORMAL * x + q * old.y
        effective = self.c0 + u * self.delta
        advancing = dx * NORMAL > 0
        b_high = ds * advancing * (1.0 - self.alpha)

        if self.legacy_update:
            kp = ds / LENGTH
            kg = ds / self.lg
            p = contact(effective + np.diag(kp / self.kbar), free + b_high, old.p)
            active_increment = b_high + kp * p / self.kbar
            pinned = np.zeros_like(advancing)
        else:
            k_high = ds * self.load_k
            kg = ds * self.gap_k
            if self.retention and ds > 0:
                receding = dx * NORMAL < 0
                b_low = np.where(receding, -ds * self.phi, b_high)
                k_low = np.where(receding, ds * self.recede_k, k_high)
                pressure = np.where(receding, self.pressure, np.inf)
                p, pinned, high = threshold_contact(effective, free, b_low, k_low, b_high, k_high,
                                                    pressure, old.p)
                active_increment = np.where(high, b_high + k_high * p, b_low + k_low * p)
            else:
                p = contact(effective + np.diag(k_high), free + b_high, old.p)
                active_increment = b_high + k_high * p
                pinned = np.zeros_like(advancing)
        y = q * old.y + u * (self.delta @ p)
        residual = free + effective @ p
        active = p > TOL
        is_open = ~active & (residual > 0.0)
        g = np.where(is_open, residual / (1.0 + kg), 0.0)
        da = np.where(active & ~pinned, active_increment, np.where(is_open, -kg * g, -residual))
        return State(old.a + da, y, p, g, x)

    def solve(self, time_s: np.ndarray, position_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.empty((len(time_s), 2 * STRIPS))
        g = np.empty_like(p)
        state = self.initial
        p[0], g[0] = state.p, state.g
        x = (position_mm - position_mm[0]) / self.lh
        dt = np.diff(time_s) / self.tau
        geometric_error = 0.0
        for i in range(1, len(time_s)):
            state = self.step(state, x[i] - state.x, dt[i - 1])
            p[i], g[i] = state.p, state.g
            geometric_gap = state.a + state.y + self.c0 @ state.p - NORMAL * state.x
            geometric_error = max(geometric_error, float(np.max(abs(state.g - geometric_gap))))
        if geometric_error > 1e-10 or np.max(abs(p * g)) > 1e-10 or np.min(p) < 0.0 or np.min(g) < 0.0:
            raise RuntimeError("Gap consistency or contact complementarity failed during integration")
        return self.force_scale * p, self.lh * g


def classical_strips(nss_mn: float, velocity: np.ndarray) -> np.ndarray:
    active = np.stack((velocity > 1e-10, velocity < -1e-10), axis=1)
    return np.repeat(active, STRIPS, axis=1) * LENGTH * (nss_mn / 3)


def integrate(spec, model: str, condition: str) -> Prediction:
    """Apply the specified constitutive law using only its commands and parameters."""
    config = spec["models"][model]
    step_s = config["step_limits_s"][condition]
    protocol = spec["command_protocols"][condition]
    parameters = {**spec["common_parameters"], **config["parameter_overrides"]}
    time_s, x_mm, velocity = command_path(protocol, spec["time_origin_s"], step_s)
    if config["variant"] == "classical":
        scale = parameters["kappa_ss_Pa_per_m"] * (H_MM / 1000) * STRIP_AREA_M2 * 1000
        return Prediction(time_s, x_mm, classical_strips(3 * scale, velocity), None)
    integrator = TwoFaceIntegrator(parameters, config["variant"])
    pressure, gap = integrator.solve(time_s, x_mm)
    return Prediction(time_s, x_mm, pressure, gap)
