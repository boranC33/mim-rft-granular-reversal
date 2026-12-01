"""Recompute the Fig. 9 physical footpad benchmark for a 90-degree switch."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data" / "source_data" / "Source Data Fig9_Physical_Footpad_MIM_RFT.xlsx"
REDUCED_DATA = ROOT / "data" / "footpad"
SOLES = ("Smooth", "Domed", "Spiked")
HELD_OUT_SOLES = SOLES[1:]
HOLD_MIN_S, HOLD_MAX_S = 0.04, 1.5
HOLD_SHEET = "Fig9c_Hold_Model_vs_Obs"
DRAG_SHEET = "Fig9d_Transient_0_30mm"
PEAK_SHEET = "Fig9ef_30Trial_Parity"
SUMMARY_SHEET = "Model_Validation_Summary"


class Calibration(NamedTuple):
    r_E: float
    tau_E_s: float
    x0_mm: float
    L_int_mm: float
    mu_0: float


class DragAnchors(NamedTuple):
    initial_compression_N: float
    mid_compression_N: float
    mid_drag_N: float


class HoldTrace(NamedTuple):
    sole: str
    time: np.ndarray
    load: np.ndarray


def hold_response(time, r_E, tau_E_s):
    return r_E + (1.0 - r_E) * np.exp(-time / tau_E_s)


def compression_response(travel, anchors, L_int_mm, x0_mm):
    excess = anchors.initial_compression_N - anchors.mid_compression_N
    return anchors.mid_compression_N + excess * np.exp(
        -np.maximum(travel - x0_mm, 0.0) / L_int_mm
    )


def drag_response(travel, anchors, calibration):
    compression = compression_response(travel, anchors, calibration.L_int_mm, calibration.x0_mm)
    excess = np.maximum(compression - anchors.mid_compression_N, 0.0)
    mobilization = -np.expm1(-travel / calibration.L_int_mm)
    return mobilization * (anchors.mid_drag_N + calibration.mu_0 * excess)


def read_inputs():
    workbook = load_workbook(WORKBOOK, read_only=True, data_only=True)
    try:
        sheets = {}
        for name in (HOLD_SHEET, DRAG_SHEET, PEAK_SHEET, SUMMARY_SHEET):
            rows = workbook[name].values
            next(rows)
            columns = next(rows)
            sheets[name] = [dict(zip(columns, row, strict=True)) for row in rows]
    finally:
        workbook.close()

    samples = {}
    with (REDUCED_DATA / "hold_samples.csv").open(encoding="ascii", newline="") as handle:
        for row in csv.DictReader(handle):
            trial_id = row["trial_id"]
            sole = row["sole"]
            trial_sole, time, load = samples.setdefault(trial_id, (sole, [], []))
            if sole != trial_sole:
                raise ValueError(f"Inconsistent sole label for trial {trial_id}")
            time.append(float(row["time_since_peak_s"]))
            load.append(float(row["normalized_compression"]))
    traces = {}
    for trial_id, (sole, trial_time, trial_load) in samples.items():
        time = np.asarray(trial_time)
        load = np.asarray(trial_load)
        if time[0] != 0 or np.any(np.diff(time) <= 0) or not np.isfinite(load).all():
            raise ValueError(f"Invalid hold time series for trial {trial_id}")
        traces[trial_id] = HoldTrace(sole, time, load)

    trial_labels = {row["trial_id"]: row["footpad_short"] for row in sheets[PEAK_SHEET]}
    if (
        len(trial_labels) != len(sheets[PEAK_SHEET])
        or trial_labels != {trial_id: trace.sole for trial_id, trace in traces.items()}
        or any(list(trial_labels.values()).count(sole) != 10 for sole in SOLES)
    ):
        raise ValueError("Expected ten matching trial IDs for each sole in both input files")

    anchors = json.loads((REDUCED_DATA / "force_anchors.json").read_text(encoding="ascii"))
    return sheets, traces, anchors


def hold_samples(traces, soles, limit_s):
    time_parts, load_parts = [], []
    for trace in traces.values():
        if trace.sole in soles:
            window = (HOLD_MIN_S <= trace.time) & (trace.time <= limit_s)
            time_parts.append(trace.time[window])
            load_parts.append(trace.load[window])
    return np.concatenate(time_parts), np.concatenate(load_parts)


def calibrate(hold_time, hold_load, travel, drag, compression, anchors):
    """Fit the five model parameters from Smooth hold samples and medians."""
    relaxation = minimize(
        lambda values: np.mean((hold_response(hold_time, *values) - hold_load) ** 2),
        x0=[0.85, 0.20],
        bounds=[(0.50, 0.99), (0.02, 5.0)],
        method="L-BFGS-B",
    )
    release = minimize(
        lambda values: np.mean((compression_response(travel, anchors, *values) - compression) ** 2),
        x0=[2.0, 1.8],
        bounds=[(0.3, 10.0), (0.0, 4.0)],
        method="L-BFGS-B",
    )
    if not relaxation.success or not release.success:
        raise RuntimeError(f"Smooth calibration failed: {relaxation.message}; {release.message}")
    r_E, tau_E_s = map(float, relaxation.x)
    L_int_mm, x0_mm = map(float, release.x)

    mobilization = -np.expm1(-travel / L_int_mm)
    unloading = compression_response(travel, anchors, L_int_mm, x0_mm)
    regressor = mobilization * np.maximum(unloading - anchors.mid_compression_N, 0.0)
    residual = drag - mobilization * anchors.mid_drag_N
    mu_0 = float(np.clip(np.dot(regressor, residual) / np.dot(regressor, regressor), 0.05, 1.0))
    return Calibration(r_E, tau_E_s, x0_mm, L_int_mm, mu_0)


def rmse(observed, predicted):
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def r_squared(observed, predicted):
    return float(1.0 - np.sum((observed - predicted) ** 2)
                 / np.sum((observed - observed.mean()) ** 2))


def mape_pct(observed, predicted):
    return float(100.0 * np.mean(np.abs((observed - predicted) / observed)))


def check_close(computed, reference, label, tolerance):
    np.testing.assert_allclose(computed, reference, atol=tolerance, rtol=0, err_msg=label)


def summarize_hold(traces, soles, calibration, *, include_long_holds=False):
    time, observed = hold_samples(traces, soles, HOLD_MAX_S)
    predicted = hold_response(time, calibration.r_E, calibration.tau_E_s)
    summary = {
        "independent_trials": sum(trace.sole in soles for trace in traces.values()),
        "n_points_le_1p5s": int(time.size),
        "mim_rft_rmse_pct_le_1p5s": 100 * rmse(observed, predicted),
        "mim_rft_r2_le_1p5s": r_squared(observed, predicted),
        "steady_rft_rmse_pct_le_1p5s": 100 * rmse(observed, 1.0),
    }
    if include_long_holds:
        full_time, full_observed = hold_samples(traces, soles, 25.0)
        full_prediction = hold_response(full_time, calibration.r_E, calibration.tau_E_s)
        summary["n_points_full"] = int(full_time.size)
        summary["mim_rft_rmse_pct_full"] = 100 * rmse(full_observed, full_prediction)
    return summary


def estimate_late_decay(traces, time_s):
    decay_by_trial = {}
    for trial_id, trace in traces.items():
        left = int(np.searchsorted(trace.time, time_s, side="right")) - 1
        if left < 0 or left >= len(trace.time) - 1:
            continue
        if trace.time[left + 1] - trace.time[left] <= 0.05:
            ratio = np.interp(time_s, trace.time, trace.load)
            decay_by_trial[trial_id] = float(100 * (1 - ratio))
    return decay_by_trial


def predict_trial_peaks(rows, missing_predrag, calibration):
    mobilization = float(-np.expm1(-calibration.x0_mm / calibration.L_int_mm))
    mu_eff = calibration.mu_0 * mobilization
    fine_grid = np.sort(np.append(np.linspace(0, 20, 401), calibration.x0_mm))
    peak_predictions, peak_errors = [], []
    for row in rows:
        trial_id = row["trial_id"]
        initial = row["Fz_pre_N"]
        if trial_id in missing_predrag:
            imputation = missing_predrag[trial_id]
            initial = imputation["peak_compression_N"] * hold_response(
                imputation["hold_duration_s"], calibration.r_E, calibration.tau_E_s
            )
        mid_drag = row["Fy_mid_steady_rft_N"]
        anchors = DragAnchors(initial, row["Fz_mid_N"], mid_drag)
        excess = max(0.0, initial - anchors.mid_compression_N)

        # After x0, write drag as (1 - a u)(B + k u), with u decreasing from 1.
        # A nonnegative slope at u = 1 proves the cusp is the global maximum.
        a = 1.0 - mobilization
        k = calibration.mu_0 * excess
        if k * (1.0 - 2.0 * a) - a * mid_drag < 0:
            raise ValueError(f"The analytical cusp does not maximize drag for trial {trial_id}")
        peak = mu_eff * excess + mobilization * mid_drag
        numeric_peak = float(np.max(drag_response(fine_grid, anchors, calibration)))
        peak_errors.append(abs(peak - numeric_peak))
        check_close(peak, numeric_peak, f"Analytical peak for trial {trial_id}", 1e-12)
        check_close(initial, row["Fz_pre_N"], f"Pre-drag compression for trial {trial_id}", 5e-5)
        check_close(peak, row["mim_pred_Fy_peak_N"], f"Workbook peak for trial {trial_id}", 5e-5)

        observed_peak = row["obs_Fy_peak_N"]
        observed_ratio = observed_peak / mid_drag
        check_close(observed_ratio, row["obs_overshoot_ratio"], f"Observed ratio for trial {trial_id}", 1e-12)
        peak_predictions.append({
            "trial_id": trial_id,
            "sole": row["footpad_short"],
            "role": "calibration" if row["footpad_short"] == "Smooth" else "out_of_sample",
            "predrag_compression_source": "SLS from indentation peak" if trial_id in missing_predrag else "measured",
            "predrag_compression_N": float(initial),
            "preload_ratio": (initial - anchors.mid_compression_N) / mid_drag,
            "peak_observed_N": observed_peak,
            "peak_mim_rft_N": peak,
            "peak_steady_rft_N": mid_drag,
            "overshoot_observed": observed_ratio,
            "overshoot_mim_rft": peak / mid_drag,
        })
    return peak_predictions, mobilization, mu_eff, max(peak_errors)


def summarize_peaks(trials, soles):
    subset = [row for row in trials if row["sole"] in soles]

    def column(name):
        return np.asarray([row[name] for row in subset])

    peak = column("peak_observed_N")
    predicted = column("peak_mim_rft_N")
    steady = column("peak_steady_rft_N")
    ratio = column("overshoot_observed")
    predicted_ratio = column("overshoot_mim_rft")
    return {
        "n": len(subset),
        "observed_overshoot_mean": float(ratio.mean()),
        "observed_overshoot_range": [float(ratio.min()), float(ratio.max())],
        "overshoot_mim_r2": r_squared(ratio, predicted_ratio),
        "overshoot_mim_rmse": rmse(ratio, predicted_ratio),
        "overshoot_mim_mape_pct": mape_pct(ratio, predicted_ratio),
        "overshoot_steady_rft_rmse": rmse(ratio, 1.0),
        "peak_mim_r2": r_squared(peak, predicted),
        "peak_mim_rmse_N": rmse(peak, predicted),
        "peak_mim_mape_pct": mape_pct(peak, predicted),
        "peak_steady_rft_rmse_N": rmse(peak, steady),
        "peak_steady_rft_mape_pct": mape_pct(peak, steady),
    }


def recompute():
    sheets, traces, reduced_anchors = read_inputs()
    drag_rows = sheets[DRAG_SHEET]

    def column(name):
        return np.asarray([row[name] for row in drag_rows], dtype=float)

    travel = column("conditional_travel_x_est_mm")
    check_close(travel, np.linspace(0, 30, 121), "Fig. 9d conditional travel grid", 1e-12)
    anchors = {sole: DragAnchors(**reduced_anchors["waveform_anchors"][sole]) for sole in SOLES}
    smooth_time, smooth_hold = hold_samples(traces, ("Smooth",), HOLD_MAX_S)
    calibration = calibrate(
        smooth_time, smooth_hold, travel, column("Smooth_obs_Fy_med_N"),
        column("Smooth_obs_neg_Fz_med_N"), anchors["Smooth"],
    )
    hold = {sole: summarize_hold(traces, (sole,), calibration, include_long_holds=True) for sole in SOLES}
    hold["OOS_Domed_Spiked"] = summarize_hold(traces, HELD_OUT_SOLES, calibration)
    waveform_metrics, waveforms = {}, {}
    for sole in SOLES:
        observed_drag = column(f"{sole}_obs_Fy_med_N")
        observed_load = column(f"{sole}_obs_neg_Fz_med_N")
        predicted_drag = drag_response(travel, anchors[sole], calibration)
        predicted_load = compression_response(travel, anchors[sole], calibration.L_int_mm, calibration.x0_mm)
        steady_drag, steady_load = anchors[sole].mid_drag_N, anchors[sole].mid_compression_N
        # The released drag medians and plotted predictions are rounded to 4 decimals.
        check_close(predicted_drag, column(f"{sole}_mim_pred_Fy_N"), f"{sole} Fig. 9d drag", 1.5e-4)
        check_close(predicted_load, column(f"{sole}_mim_pred_neg_Fz_N"), f"{sole} Fig. 9d compression", 1.5e-4)
        check_close(steady_drag, column(f"{sole}_steady_rft_Fy_N"), f"{sole} steady drag anchor", 5.1e-5)
        check_close(anchors[sole].initial_compression_N, observed_load[0], f"{sole} initial compression", 5.1e-5)
        waveform_metrics[sole] = {
            "independent_trials": hold[sole]["independent_trials"],
            "travel_grid_points": int(travel.size),
            "fz_mim_r2_0_30mm": r_squared(observed_load, predicted_load),
            "fz_mim_rmse_N": rmse(observed_load, predicted_load),
            "fz_steady_rft_rmse_N": rmse(observed_load, steady_load),
            "fy_mim_r2_0_30mm": r_squared(observed_drag, predicted_drag),
            "fy_mim_rmse_N": rmse(observed_drag, predicted_drag),
            "fy_steady_rft_rmse_N": rmse(observed_drag, steady_drag),
            "obs_median_peak_Fy_N": float(observed_drag.max()),
            "pred_peak_Fy_N": float(predicted_drag.max()),
        }
        waveforms[sole] = (observed_drag, predicted_drag, steady_drag,
                           observed_load, predicted_load, steady_load)

    missing_predrag = reduced_anchors["missing_predrag_compression"]
    expected_missing = {row["trial_id"] for row in sheets[PEAK_SHEET]
                        if row["fzp_source"] == "sls_predicted_from_peak"}
    if missing_predrag.keys() != expected_missing:
        raise ValueError("Pre-drag imputation inputs do not match the workbook trial records")
    trials, mobilization, mu_eff, peak_check = predict_trial_peaks(sheets[PEAK_SHEET], missing_predrag, calibration)
    cohorts = {
        "all_30_trials": SOLES,
        "calibration_Smooth_n10": ("Smooth",),
        "out_of_sample_Domed_Spiked_n20": HELD_OUT_SOLES,
        "out_of_sample_Domed_n10": ("Domed",),
        "out_of_sample_Spiked_n10": ("Spiked",),
    }
    peaks = {name: summarize_peaks(trials, soles) for name, soles in cohorts.items()}

    hold_rows = sheets[HOLD_SHEET]
    hold_grid = np.asarray([row["tau_since_peak_s"] for row in hold_rows])
    hold_prediction = hold_response(hold_grid, calibration.r_E, calibration.tau_E_s)
    # Allow one displayed unit for the five-decimal curve and optimizer roundoff.
    check_close(hold_prediction, [row["mim_rft_sls_pred"] for row in hold_rows], "Fig. 9c SLS", 1e-5)
    check_summary(sheets[SUMMARY_SHEET], hold, waveform_metrics, peaks)
    report = {
        "direction_switch_degrees": 90,
        "protocol": "Vertical indentation, fixed-pose hold, unidirectional horizontal drag",
        "independent_unit": "One freshly prepared bed per trial",
        "independent_trials": len(traces),
        "calibrated_only_on": "Smooth",
        "calibration": calibration._asdict(),
        "zero_refit_sole_transfer": list(HELD_OUT_SOLES),
        "waveform_conditioning": "Sole-level initial compression and 40-60 mm steady force anchors",
        "peak_conditioning": "Trial-level force amplitudes with one SLS imputation for missing pre-drag load",
        "travel": "Conditional nominal-speed estimate: 20 * (t - drag onset) mm; no synchronized encoder",
        "horizontal_reversal_tested": False,
        "intrinsic_sole_pitching_couple_tested": False,
        "hold_fit_window_s": [HOLD_MIN_S, HOLD_MAX_S],
        "hold_validation": hold,
        "hold_decay_at_20s_pct_by_trial": estimate_late_decay(traces, 20.0),
        "waveform_validation_0_30mm": waveform_metrics,
        "peak_and_overshoot_validation": peaks,
        "overshoot_intercept": mobilization,
        "overshoot_preload_slope": mu_eff,
        "max_analytical_vs_numeric_peak_difference_N": peak_check,
        "trial_predictions": trials,
    }
    return report, (hold_rows, hold_grid, hold_prediction, traces), (travel, waveforms)


def check_summary(rows, hold, waveforms, peaks):
    summaries = {
        "Hold (tau<=1.5s)": (hold, 1e-5),
        "Drag transient (0-30mm)": (waveforms, 1.5e-4),
        "Peak & overshoot (timing-free)": (peaks, 1.5e-4),
    }
    for row in rows:
        metrics, tolerance = summaries[row["stage"]]
        for key, value in metrics[row["cohort"]].items():
            if key in row and row[key] is not None:
                check_close(value, row[key], f"{row['stage']} {row['cohort']} {key}", tolerance)


def plot_panels(path, hold, drag, trials, intercept, slope):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"Smooth": "#536273", "Domed": "#177D74", "Spiked": "#B35D42"}
    markers = {"Smooth": "o", "Domed": "s", "Spiked": "^"}
    representatives = {"Smooth": "S1", "Domed": "R2", "Spiked": "T1"}
    fig = plt.figure(figsize=(10, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    c = fig.add_subplot(grid[0, 0])
    vertical = grid[0, 1].subgridspec(2, 1)
    d_top = fig.add_subplot(vertical[0])
    d_bottom = fig.add_subplot(vertical[1], sharex=d_top)
    e = fig.add_subplot(grid[1, 0])
    f = fig.add_subplot(grid[1, 1])

    rows, time, predicted, traces = hold
    lower = np.asarray([row["pooled_Q25_obs"] for row in rows], dtype=float)
    upper = np.asarray([row["pooled_Q75_obs"] for row in rows], dtype=float)
    c.axvspan(HOLD_MAX_S, time[-1], color="0.95")
    c.fill_between(time, lower, upper, color="0.78", alpha=0.55, label="Pooled IQR")
    for sole, trial_id in representatives.items():
        tr = traces[trial_id]
        samples = np.flatnonzero(tr.time >= HOLD_MIN_S)
        segments = np.split(samples, np.flatnonzero(np.diff(tr.time[samples]) > 0.055) + 1)
        for idx, segment in enumerate(segments):
            c.plot(tr.time[segment], tr.load[segment], color=colors[sole], lw=0.85,
                   label=sole if idx == 0 else None)
    within = time <= HOLD_MAX_S
    c.plot(time[within], predicted[within], color="#2A59A5", label="MIM-RFT")
    c.plot(time[~within], predicted[~within], ":", color="#2A59A5")
    c.axhline(1.0, color="0.30", linestyle="--", label="Classical 3D-RFT")
    c.set(xscale="log", xlabel="Hold time since peak compression (s)", ylabel="Normalized compression")
    c.legend(fontsize=7, ncols=2)

    travel, waveforms = drag
    for sole, wave in waveforms.items():
        for axis, (observed, prediction, steady) in zip((d_top, d_bottom), (wave[:3], wave[3:]), strict=True):
            axis.plot(travel, observed, color=colors[sole], lw=1.2)
            positive = prediction > 0
            axis.plot(travel[positive], prediction[positive], "--", color=colors[sole], lw=1.2)
            axis.axhline(steady, linestyle=":", color=colors[sole], lw=1.0)
            axis.set(yscale="log", xlim=(0, 30))
    d_top.tick_params(labelbottom=False)
    d_top.set(ylabel="Drag (N)")
    d_bottom.set(xlabel="Conditional travel (mm)", ylabel="Compression (N)")
    d_top.legend(handles=[
        Line2D([], [], color="0.3", ls=style, label=label)
        for style, label in (("-", "Observed median"), ("--", "MIM-RFT"), (":", "Classical 3D-RFT"))
    ], fontsize=7)

    preload = np.linspace(0, 1.05 * max(row["preload_ratio"] for row in trials), 200)
    parity = np.linspace(0, 1.05 * max(row["peak_observed_N"] for row in trials), 200)
    overshoot = slope * preload + intercept
    for axis, x, y in ((e, preload, overshoot), (f, parity, parity)):
        axis.fill_between(x, 0.9 * y, 1.1 * y, color="0.90")
        axis.plot(x, y, color="0.25", lw=1.0, ls="--")
    e.axhline(1, color="0.55", linestyle=":")
    for sole in SOLES:
        subset = [row for row in trials if row["sole"] == sole]
        style = {"c": colors[sole], "marker": markers[sole], "s": 20, "label": sole}
        e.scatter([row["preload_ratio"] for row in subset],
                  [row["overshoot_observed"] for row in subset], **style)
        f.scatter([row["peak_mim_rft_N"] for row in subset],
                  [row["peak_observed_N"] for row in subset], **style)
        f.scatter([row["peak_steady_rft_N"] for row in subset],
                  [row["peak_observed_N"] for row in subset],
                  marker=markers[sole], s=20, facecolors="none", edgecolors="0.45")
    e.legend(fontsize=7)
    e.set(xlabel="Preload ratio", ylabel="Observed overshoot ratio")
    f.set(xlabel="Predicted peak drag (N)", ylabel="Observed peak drag (N)",
          xlim=(0, parity[-1]), ylim=(0, parity[-1]), aspect="equal")
    for axis, label in zip((c, d_top, e, f), "cdef", strict=True):
        axis.set_title(label, loc="left", fontweight="bold")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write metrics JSON and Fig. 9c-f PNG here")
    args = parser.parse_args()
    report, hold_plot, drag_plot = recompute()
    calibration = report["calibration"]
    hold = report["hold_validation"]["OOS_Domed_Spiked"]
    parity = report["peak_and_overshoot_validation"]
    peaks = parity["out_of_sample_Domed_Spiked_n20"]
    print("90-degree footpad switch | Smooth calibration (10 independent beds)")
    print(f"r_E={calibration['r_E']:.4f}, tau_E={calibration['tau_E_s']:.4f} s, "
          f"x0={calibration['x0_mm']:.3f} mm, L_int={calibration['L_int_mm']:.3f} mm, "
          f"mu_0={calibration['mu_0']:.4f}")
    print(f"Domed and Spiked zero-refit transfer ({hold['independent_trials']} independent beds)")
    print(f"Hold RMSE {hold['mim_rft_rmse_pct_le_1p5s']:.2f}% vs "
          f"{hold['steady_rft_rmse_pct_le_1p5s']:.2f}% classical 3D-RFT; "
          f"R^2={hold['mim_rft_r2_le_1p5s']:.3f}; {hold['n_points_le_1p5s']} samples")
    for sole in HELD_OUT_SOLES:
        wave = report["waveform_validation_0_30mm"][sole]
        print(f"{sole} drag RMSE {wave['fy_mim_rmse_N']:.2f} N vs "
              f"{wave['fy_steady_rft_rmse_N']:.2f} N classical 3D-RFT; "
              f"R^2={wave['fy_mim_r2_0_30mm']:.3f}")
    print(f"Overshoot R^2={parity['all_30_trials']['overshoot_mim_r2']:.3f} overall; "
          f"{peaks['overshoot_mim_r2']:.3f} out of sample")
    print(f"Out-of-sample peak RMSE {peaks['peak_mim_rmse_N']:.2f} N vs "
          f"{peaks['peak_steady_rft_rmse_N']:.2f} N classical 3D-RFT; "
          f"MAPE {peaks['peak_mim_mape_pct']:.1f}% vs {peaks['peak_steady_rft_mape_pct']:.1f}%")
    print("Workbook consistency and analytical peak checks passed.")
    if args.output_dir is not None:
        output = ROOT / args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        (output / "footpad_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")
        plot_panels(output / "fig09_quantitative.png", hold_plot, drag_plot, report["trial_predictions"],
                    report["overshoot_intercept"], report["overshoot_preload_slope"])


if __name__ == "__main__":
    main()
