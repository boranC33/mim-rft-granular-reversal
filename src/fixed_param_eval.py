"""Reproduce Figure 8 and Supplementary Table 3 at fixed parameters.

By default this command regenerates the eight model trajectories and the
100 ms soft-braking control from commanded kinematics and archived parameter
values. DEM observations are supplied as reduced loads and moments. The
published workbook, archived native-frame model resultants and archived
crossing brackets serve as numerical references. The optional re-score mode
uses the archived numerical outputs directly. Model calibration and DEM were
upstream operations.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from openpyxl import load_workbook

sys.dont_write_bytecode = True
from fixed_param_model import DEPTH, H_MM, STRIPS, classical_strips, command_path, integrate, resultants


DATA = Path(__file__).resolve().parents[1] / "data"
WORKBOOK = "Source Data Fig8_Constitutive_Boundary_Ablation.xlsx"
DEPOSIT = DATA / "fixed_param"
CLASSICAL = "Classical 3D-RFT"
SINGLE_LENGTH = "Single-length interface"
BASELINE = "Baseline MIM-RFT"
REJUVENATION = "Flow-rejuvenated MIM-RFT"
WAKE = "Measured open-trench wake profile"
WAKE_REJUVENATION = "Wake profile with flow rejuvenation"
RETENTION = "Receding-face contact retention"
COMBINED = "Wake, rejuvenation and retention"
LONG_CONTROL = "Flow rejuvenation, 100 ms sensitivity"
DEM = "DEM"
MODELS = (CLASSICAL, SINGLE_LENGTH, BASELINE, REJUVENATION, WAKE,
          WAKE_REJUVENATION, RETENTION, COMBINED)
PLOTTED_REVERSAL = (CLASSICAL, BASELINE, WAKE_REJUVENATION, DEM)
PLOTTED_HOLD = (BASELINE, REJUVENATION, LONG_CONTROL, DEM)
SOFT_BRAKING = "soft_braking"
SLOW = "slow_reversal_2_mm_s"
FAST = "fast_reversal_6_mm_s"
CONDITIONS = (SOFT_BRAKING, SLOW, FAST)
SAVED_COUNTS = (16, 15, 5)  # Includes one pre-brake endpoint.
NSS_MN = 7.86002960315389
BRAKE_START_S = 1.64
STOP_S = 1.74
END_S = 2.34
TIME_TOL_S = 4e-6
LOAD_ZERO_MN = 1e-9
ROBUST_LOAD_MN = 0.01
RESULTANT_COLUMNS = ("n_plus_mn", "n_minus_mn", "pitch_moment_un_m")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_close(actual, expected, label: str, atol: float = 5e-11) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg=label)


def csv_groups(filename: str, numeric_columns: tuple[str, ...]):
    groups = {}
    with (DEPOSIT / filename).open("r", encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == ["model", "condition", *numeric_columns],
              f"Unexpected columns in {filename}")
        for row in reader:
            key = row["model"], row["condition"]
            values = [float(row[name]) if row[name] else np.nan for name in numeric_columns]
            groups.setdefault(key, []).append(values)
    return {key: np.asarray(records) for key, records in groups.items()}


def native_resultants():
    data = csv_groups("sampled_resultants.csv", ("time_s", "travel_mm", *RESULTANT_COLUMNS))
    input_models = (DEM, *MODELS[1:])
    check(set(data) == {(model, condition) for model in input_models for condition in CONDITIONS},
          "Unexpected model or condition in the native-frame extract")
    for condition, count in zip(CONDITIONS, SAVED_COUNTS, strict=True):
        reference = data[DEM, condition]
        check_close(np.median(np.diff(reference[:, 0])), 0.05, f"{condition} save interval", 2e-6)
        for model in input_models:
            rows = data[model, condition]
            check(len(rows) == count and np.all(np.diff(rows[:, 0]) > 0), f"{model} {condition} frames")
            check(np.isfinite(rows[:, [0, 2, 3, 4]]).all(), f"{model} {condition} nonfinite value")
            check(np.all(rows[:, 2:4] >= 0), f"{model} {condition} negative face load")
            check_close(rows[:, :2], reference[:, :2], f"{model} {condition} frame alignment")
            if condition == SOFT_BRAKING:
                check(np.isnan(rows[:, 1]).all(), "Soft-braking travel column must be blank")
            else:
                check(np.all(np.diff(rows[:, 1]) > 0), f"{condition} travel must increase")
        data[CLASSICAL, condition] = classical_resultants(condition, reference)
    return data


def classical_resultants(condition: str, frames: np.ndarray) -> np.ndarray:
    """Use the instantaneous leading face and a linear depth-pressure profile."""
    if condition == SOFT_BRAKING:
        direction = np.where(frames[:, 0] < STOP_S, 1.0, 0.0)
    else:
        direction = -np.ones(len(frames))
    return np.column_stack((frames[:, :2], resultants(classical_strips(NSS_MN, direction))))


def brake_masks(time: np.ndarray):
    ramp = (time >= BRAKE_START_S - TIME_TOL_S) & (time < STOP_S - TIME_TOL_S)
    hold = (time >= STOP_S - TIME_TOL_S) & (time <= END_S + TIME_TOL_S)
    pre = np.flatnonzero(time < BRAKE_START_S - TIME_TOL_S)
    check(len(pre) == 1 and ramp.sum() == 2 and hold.sum() == 13, "Soft-braking window frame counts")
    ramp_frames = np.flatnonzero(ramp)
    hold_frames = np.flatnonzero(hold)
    windows = {
        "Across braking anchors": [pre[-1], hold_frames[0]],
        "Within braking": [ramp_frames[0], ramp_frames[-1]],
        "Post-stop hold": [hold_frames[0], hold_frames[-1]],
    }
    return ramp | hold, windows


def co_loaded(face_loads: np.ndarray, threshold: float) -> np.ndarray:
    return np.all(face_loads > threshold, axis=1)


def crossing(pair: np.ndarray):
    """Interpolate the linear resultants and reject simultaneous zero load."""
    travel, plus, minus, moment = pair.T
    force = minus - plus
    check(travel[0] < travel[1] and
          ((force[0] < -LOAD_ZERO_MN <= force[1]) or (force[0] > LOAD_ZERO_MN >= force[1])),
          "Invalid candidate net-force crossing bracket")
    fraction = np.clip(-force[0] / (force[1] - force[0]), 0.0, 1.0)
    interpolated = (1 - fraction) * pair[0] + fraction * pair[1]
    if min(interpolated[1:3]) <= LOAD_ZERO_MN:
        return None
    check_close(interpolated[1], interpolated[2], "Equal face loads at crossing", 2e-9)
    return {"travel_mm": float(interpolated[0]), "pitch_moment_un_m": float(interpolated[3]),
            "bracket_mm": travel.tolist(), "bracket_pitch_moment_un_m": moment.tolist()}


def reversal_crossings(native, regenerated_brackets):
    archived = csv_groups("reversal_crossing_brackets.csv", ("travel_mm", *RESULTANT_COLUMNS))
    check(set(archived) == {(model, condition) for model in MODELS for condition in (SLOW, FAST)},
          "Unexpected model or condition in the crossing extract")
    results = {}
    for key, pair in archived.items():
        check(pair.shape == (2, 4) and np.isfinite(pair).all() and np.all(pair[:, 1:3] >= 0),
              f"Invalid dense crossing rows for {key}")
        if regenerated_brackets:
            check_close(regenerated_brackets[key], pair, f"Regenerated dense crossing rows for {key}")
            pair = regenerated_brackets[key]
        results[key] = crossing(pair)
    for condition in (SLOW, FAST):
        rows = native[DEM, condition]
        net = rows[:, 3] - rows[:, 2]
        candidates = np.flatnonzero((net[:-1] < -LOAD_ZERO_MN) & (net[1:] > LOAD_ZERO_MN))
        check(len(candidates) > 0, f"Missing measured crossing for {condition}")
        i = candidates[0]
        results[DEM, condition] = crossing(rows[i:i + 2, 1:])
        check(results[DEM, condition] is not None, f"Unloaded measured crossing for {condition}")
    return results


def reversal_mask(protocol, times):
    _, turn, stop = protocol["phase_transition_s"]
    return (times >= turn - 1e-10) & (times <= stop + 1e-10)


def travel_from_turn(protocol, position_mm):
    turn = protocol["phase_transition_s"][1]
    start_pose = next(segment[2] for segment in protocol["segments"] if abs(segment[0] - turn) <= 1e-10)
    return start_pose - position_mm


def regenerate_trajectories(native):
    with (DEPOSIT / "model_inputs.json").open("r", encoding="ascii") as stream:
        spec = json.load(stream)
    check(set(spec["models"]) == {*MODELS, LONG_CONTROL}, "Unexpected fixed-parameter model input names")
    check(set(spec["command_protocols"]) == set(CONDITIONS), "Unexpected commanded protocols")
    predictions = {}
    brackets = {}
    max_resultant_delta = 0.0
    for model in MODELS:
        for condition in CONDITIONS:
            key = model, condition
            prediction = integrate(spec, *key)
            predictions[key] = prediction
            reference = native[key]
            sampled = prediction.sample(reference[:, 0])
            check_close(sampled, reference[:, 2:], f"Regenerated native-frame resultants for {key}")
            max_resultant_delta = max(max_resultant_delta, float(np.max(abs(sampled - reference[:, 2:]))))
            native[key] = np.column_stack((reference[:, :2], sampled))
            if condition == SOFT_BRAKING:
                continue
            protocol = spec["command_protocols"][condition]
            mask = reversal_mask(protocol, prediction.time_s)
            travel = travel_from_turn(protocol, prediction.position_mm[mask])
            dense = resultants(prediction.strips_mn[mask])
            net = dense[:, 1] - dense[:, 0]
            changes = ((net[:-1] < -LOAD_ZERO_MN) & (net[1:] >= -LOAD_ZERO_MN) |
                       (net[:-1] > LOAD_ZERO_MN) & (net[1:] <= LOAD_ZERO_MN))
            candidates = np.flatnonzero(changes)
            check(len(candidates) == 1, f"Unexpected dense net-force transitions for {key}")
            indices = slice(candidates[0], candidates[0] + 2)
            brackets[key] = np.column_stack((travel[indices], dense[indices]))
    predictions[LONG_CONTROL, SOFT_BRAKING] = integrate(spec, LONG_CONTROL, SOFT_BRAKING)
    return spec, predictions, brackets, max_resultant_delta


def score_models(data, crossings):
    brake, windows = brake_masks(data[DEM, SOFT_BRAKING][:, 0])
    masks = (brake, np.ones(15, dtype=bool), np.ones(5, dtype=bool))
    scores = {}
    for model in (DEM, *MODELS):
        per_condition = {}
        co_load = np.zeros(2, dtype=int)
        for condition, mask in zip(CONDITIONS, masks, strict=True):
            observed = data[DEM, condition][mask, 2:]
            predicted = data[model, condition][mask, 2:]
            delta = predicted - observed
            net = (delta[:, 1] - delta[:, 0]) / NSS_MN
            moment = delta[:, 2] / (NSS_MN * H_MM)
            per_condition[condition] = np.mean(np.column_stack((net, moment)) ** 2, axis=0)
            if condition != SOFT_BRAKING:
                observed_overlap = co_loaded(observed[:, :2], LOAD_ZERO_MN)
                for i, threshold in enumerate((LOAD_ZERO_MN, ROBUST_LOAD_MN)):
                    co_load[i] += np.count_nonzero(observed_overlap & co_loaded(predicted[:, :2], threshold))
        mse = np.mean(list(per_condition.values()), axis=0)
        increments = {window: float(np.diff(data[model, SOFT_BRAKING][indices, 2])[0])
                      for window, indices in windows.items()}
        scores[model] = {
            "force_nrmse": float(np.sqrt(mse[0])) if model != DEM else None,
            "moment_nrmse": float(np.sqrt(mse[1])) if model != DEM else None,
            "joint_nrmse": float(np.sqrt(mse.mean())) if model != DEM else None,
            "per_condition_nrmse": {condition: list(np.sqrt(value))
                                     for condition, value in per_condition.items()} if model != DEM else None,
            "co_loaded_1e_9_mn": int(co_load[0]),
            "co_loaded_0_01_mn": int(co_load[1]),
            "across_braking_change_mn": increments["Across braking anchors"],
            "post_stop_change_mn": increments["Post-stop hold"],
            "slow_crossing": crossings[model, SLOW],
            "fast_crossing": crossings[model, FAST],
        }
    for model in MODELS:
        row = scores[model]
        row["reduction_vs_classical_pct"] = 100 * (1 - row["joint_nrmse"] / scores[CLASSICAL]["joint_nrmse"])
        row["reduction_vs_baseline_pct"] = 100 * (1 - row["joint_nrmse"] / scores[BASELINE]["joint_nrmse"])
    return scores, windows


def workbook_groups(book, tab: str, width: int):
    groups = {}
    for row in book[tab].iter_rows(min_row=2, max_col=1 + width, values_only=True):
        groups.setdefault(row[0], []).append(row[1:])
    return {key: np.asarray(values, dtype=float) for key, values in groups.items()}


def verify_scorecard(book, scores):
    columns = ("force_nrmse", "moment_nrmse", "joint_nrmse", "reduction_vs_classical_pct",
               "reduction_vs_baseline_pct", "co_loaded_1e_9_mn", "co_loaded_0_01_mn",
               "across_braking_change_mn", "post_stop_change_mn")
    reference = workbook_groups(book, "Fig8d and SuppTable3", 13)
    check(tuple(reference) == MODELS, "Unexpected model rows in the published scorecard")
    for model in MODELS:
        row = scores[model]
        values = [row[col] for col in columns]
        for result in (row["slow_crossing"], row["fast_crossing"]):
            values.extend([result["travel_mm"], result["pitch_moment_un_m"]] if result else [np.nan, np.nan])
        check_close(values, reference[model][0], f"Published scorecard values for {model}")
    check(scores[DEM]["co_loaded_1e_9_mn"] == scores[DEM]["co_loaded_0_01_mn"] == 20,
          "Measured co-loading counts")
    check_close(scores[DEM]["post_stop_change_mn"], -0.576, "Published DEM post-stop loss to three decimals", 5e-4)
    check_close([scores[DEM][k]["pitch_moment_un_m"] for k in ("slow_crossing", "fast_crossing")],
                [-2.211, -2.031], "Published DEM crossing moments to three decimals", 5e-4)


def load_plot_data(book, native, windows):
    curves = {
        "hold": workbook_groups(book, "Fig8a", 2),
        "loads": workbook_groups(book, "Fig8b", 3),
        "depths": workbook_groups(book, "Fig8c", 3),
    }
    check(set(curves["hold"]) == set(PLOTTED_HOLD), "Unexpected Fig. 8a series")
    check(set(curves["loads"]) == set(curves["depths"]) == set(PLOTTED_REVERSAL), "Unexpected Fig. 8b-c series")
    for model in PLOTTED_REVERSAL:
        load = curves["loads"][model]
        depth = curves["depths"][model]
        check_close(load[:, 0], depth[:, 0], f"{model} Fig. 8b-c travel alignment")
        check(np.array_equal(load[:, 1:] > LOAD_ZERO_MN, np.isfinite(depth[:, 1:])),
              f"{model} pressure centers require a loaded face")
    observed_hold = native[DEM, SOFT_BRAKING]
    observed_slow = native[DEM, SLOW]
    check_close(curves["hold"][DEM], np.column_stack(((observed_hold[:, 0] - STOP_S) * 1000, observed_hold[:, 2])),
                "Fig. 8a observed load and time")
    check_close(curves["loads"][DEM], observed_slow[:, 1:4], "Fig. 8b observed travel and loads")
    sensitivity = curves["hold"][LONG_CONTROL]
    check(sensitivity.shape == (5, 2), "Long-timescale control requires five anchor predictions")
    anchors = list(book["Fig8a anchors"].iter_rows(min_row=2, values_only=True))
    check(len(anchors) == 9, "Unexpected Fig. 8a anchor rows")
    for model, window, start_ms, end_ms, y0, y1, p0, p1, dy, dp in anchors:
        frames = observed_hold[windows[window]]
        times_ms = (frames[:, 0] - STOP_S) * 1000
        check_close(times_ms, [start_ms, end_ms], f"{model} {window} anchor times")
        check_close(frames[:, 2], [y0, y1], f"{model} {window} measured anchors")
        check_close(y1 - y0, dy, f"{window} measured anchor delta")
        if model == LONG_CONTROL:
            predictions = np.interp(times_ms, sensitivity[:, 0], sensitivity[:, 1])
        else:
            predictions = native[model, SOFT_BRAKING][windows[window], 2]
        check_close(predictions, [p0, p1], f"{model} {window} predicted anchors")
        check_close(np.diff(predictions)[0], dp, f"{model} {window} predicted anchor delta")
    return curves


def regenerate_plot_data(curves, spec, predictions):
    protocol = spec["command_protocols"][SOFT_BRAKING]
    times, _, _ = command_path(protocol, spec["time_origin_s"], 0.001)
    times = times[times >= 1.60 - TIME_TOL_S]
    for model in (BASELINE, REJUVENATION, LONG_CONTROL):
        reference = curves["hold"][model]
        sample_times = STOP_S + reference[:, 0] / 1000 if model == LONG_CONTROL else times
        sampled = predictions[model, SOFT_BRAKING].sample(sample_times)
        values = np.column_stack(((sample_times - STOP_S) * 1000, sampled[:, 0]))
        check_close(values, reference, f"Regenerated Fig. 8a curve for {model}")
        curves["hold"][model] = values

    protocol = spec["command_protocols"][SLOW]
    time, position, velocity = command_path(protocol, spec["time_origin_s"], 0.001)
    mask = reversal_mask(protocol, time)
    travel = travel_from_turn(protocol, position[mask])
    for model in (CLASSICAL, BASELINE, WAKE_REJUVENATION):
        if model == CLASSICAL:
            strip = classical_strips(NSS_MN, velocity[mask])
        else:
            strip = predictions[model, SLOW].sample_strips(time[mask])
        face_loads = resultants(strip)[:, :2]
        depths = np.column_stack((strip[:, :STRIPS] @ DEPTH, strip[:, STRIPS:] @ DEPTH))
        depths = np.divide(depths, face_loads, out=np.full_like(depths, np.nan),
                           where=face_loads > LOAD_ZERO_MN)
        for tab, values in (("loads", face_loads), ("depths", depths)):
            table = np.column_stack((travel, values))
            check_close(table, curves[tab][model], f"Regenerated Fig. 8b-c {tab} for {model}")
            curves[tab][model] = table


def matched_model_resultants(model, travel, spec, predictions):
    sampled = []
    for condition in (SLOW, FAST):
        prediction = predictions[model, condition]
        protocol = spec["command_protocols"][condition]
        mask = reversal_mask(protocol, prediction.time_s)
        dense_travel = travel_from_turn(protocol, prediction.position_mm[mask])
        check(np.all(np.diff(dense_travel) > 0), "Reversal travel must increase for matched-travel interpolation")
        time = np.interp(travel, dense_travel, prediction.time_s[mask], left=np.nan, right=np.nan)
        sampled.append(prediction.sample(time))
    delta = sampled[1] - sampled[0]
    return np.column_stack((delta[:, 1], delta[:, 1] - delta[:, 0], delta[:, 2]))


def summarize_reversal(book, native, curves, spec, predictions):
    matched = workbook_groups(book, "Matched reversal", 4)
    observed = matched[DEM]
    check(observed.shape == (5, 4), "Expected five matched saved reversal travels")
    slow, fast = native[DEM, SLOW], native[DEM, FAST]
    indices = [np.argmin(abs(slow[:, 1] - travel)) for travel in fast[:, 1]]
    paired_slow = slow[indices]
    check_close(paired_slow[:, 1], fast[:, 1], "Matched DEM reversal travel", 1e-5)
    check_close(observed[:, 0], fast[:, 1], "Matched grid uses the fast branch's saved travels", 1e-5)
    delta = fast[:, 2:] - paired_slow[:, 2:]
    check_close(observed[:, 1:], np.column_stack((delta[:, 1], delta[:, 1] - delta[:, 0], delta[:, 2])),
                "Matched DEM reversal contrasts")
    rate = {}
    for model, rows in matched.items():
        check_close(rows[:, 0], observed[:, 0], f"{model} matched reversal travel")
        contrast = rows[:, 1]
        if predictions and model != DEM:
            recomputed = matched_model_resultants(model, rows[:, 0], spec, predictions)
            check_close(recomputed, rows[:, 1:], f"{model} matched-travel resultants")
            contrast = recomputed[:, 0]
        rate[model] = {"mean_fast_minus_slow_n_minus_mn": float(contrast.mean()),
                       "matching_dem_signs": int(np.count_nonzero(np.sign(contrast) == np.sign(observed[:, 1])))}
    check_close([rate[m]["mean_fast_minus_slow_n_minus_mn"] for m in (DEM, BASELINE, REJUVENATION, COMBINED)],
                [-0.100, -0.003, 0.005, 0.055], "Published matched reversal means to three decimals", 5e-4)
    check([rate[m]["matching_dem_signs"] for m in (BASELINE, REJUVENATION, COMBINED)] == [2, 1, 3],
          "Published matched reversal contrast signs")
    wake_end = native[WAKE_REJUVENATION, SLOW][-1]
    sampled_end = slow[-1]
    check_close([wake_end[3], sampled_end[3]], [4.37, 2.19], "Fig. 8b endpoint loads to two decimals", 5e-3)
    wake_depth = float(np.nanmedian(curves["depths"][WAKE_REJUVENATION][:, 2]))
    dem_depth = float(np.nanmedian(curves["depths"][DEM][:, 2]))
    check_close([wake_depth, dem_depth], [0.85, 0.85], "Fig. 8c typical depth relative to embedment", 0.02)
    return {
        "matched_travel_count": len(observed),
        "matched_reversal": rate,
        "slow_end_travel_mm": float(sampled_end[1]),
        "slow_end_dem_n_minus_mn": float(sampled_end[3]),
        "slow_end_wake_rejuvenation_n_minus_mn": float(wake_end[3]),
        "slow_end_dem_n_plus_mn": float(sampled_end[2]),
        "median_loaded_dem_hcp_minus_over_h": dem_depth,
        "median_loaded_wake_hcp_minus_over_h": wake_depth,
    }


def compute(*, rescore_only=False):
    native = native_resultants()
    spec, predictions, brackets, max_resultant_delta = {}, {}, {}, None
    if not rescore_only:
        spec, predictions, brackets, max_resultant_delta = regenerate_trajectories(native)
    scores, windows = score_models(native, reversal_crossings(native, brackets))
    book = load_workbook(DATA / "source_data" / WORKBOOK, read_only=True, data_only=True)
    try:
        verify_scorecard(book, scores)
        curves = load_plot_data(book, native, windows)
        if predictions:
            regenerate_plot_data(curves, spec, predictions)
        reversal = summarize_reversal(book, native, curves, spec, predictions)
    finally:
        book.close()
    result = {"prepared_beds": 1, "dem_save_interval_ms": 50,
              "scored_frames": dict(zip(CONDITIONS, (15, 15, 5), strict=True)),
              "force_normalization_mn": NSS_MN, "embedment_depth_mm": H_MM,
              "evaluation_mode": "archived_resultant_rescore" if rescore_only else "regenerated_predictions",
              "regenerated_trajectory_count": len(predictions),
              "max_native_resultant_absolute_difference": max_resultant_delta,
              "scores": scores, **reversal}
    return result, curves


def draw_figure(path: Path, result, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    hold, loads, depths, error = axs.flat
    styles = {
        DEM: {"color": "#202020", "marker": "o", "linestyle": "none", "markersize": 3},
        CLASSICAL: {"color": "#929292", "linestyle": ":"},
        BASELINE: {"color": "#4C5C70", "linestyle": "--"},
        REJUVENATION: {"color": "#1C7086"},
        WAKE_REJUVENATION: {"color": "#BC5C36"},
        LONG_CONTROL: {"color": "#816296", "marker": "D", "markerfacecolor": "white", "markersize": 4},
    }
    hold.axvspan(-100, 0, color="#eeeeee")
    for model in PLOTTED_HOLD:
        time, force = curves["hold"][model].T
        hold.plot(time, force, label=model, linewidth=1, **styles[model])
    hold.set(xlabel="Time from stop (ms)", ylabel=r"Formerly advancing load $N_+$ (mN)")
    hold.legend(frameon=False, fontsize=7)
    for ax, tab, ylabel in ((loads, "loads", "Face load (mN)"), (depths, "depths", "Pressure-center depth / H")):
        for model in PLOTTED_REVERSAL:
            travel, plus, minus = curves[tab][model].T
            style_plus = {**styles[model], "alpha": 0.5}
            if model == DEM:
                style_plus["markerfacecolor"] = "white"
            ax.plot(travel, plus, linewidth=0.9, **style_plus)
            ax.plot(travel, minus, linewidth=1.3, label=model, **styles[model])
        ax.set(xlabel="Slow-reversal travel (mm)", ylabel=ylabel)
    loads.legend(frameon=False, fontsize=7)
    depths.text(0.02, 0.04, "+x: lighter/open   -x: darker/filled", transform=depths.transAxes, fontsize=7)
    scores = result["scores"]
    bar_values = [scores[model]["joint_nrmse"] for model in MODELS]
    bars = error.barh(MODELS, bar_values, color=["#1C7086" if m == REJUVENATION else "#a8a8a8" for m in MODELS])
    error.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    error.set(xlabel="Joint normalized RMSE", xlim=(0, 1.05))
    error.tick_params(axis="y", labelsize=7)
    error.invert_yaxis()
    for label, ax in zip("abcd", axs.flat, strict=True):
        ax.set_title(label, loc="left", fontweight="bold")
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def display_number(value: float | None, decimals: int = 3) -> str:
    if value is None:
        return "-"
    if abs(value) < 1e-8:
        value = 0.0
    return f"{value:.{decimals}f}"


def print_results(result):
    scores = result["scores"]
    print("Figure 8 and Supplementary Table 3")
    print(f"{'Model or observation':40} {'Joint NRMSE':>11} {'Co-loaded':>14} {'Post-stop (mN)':>14}")
    for model, row in scores.items():
        count = f"{row['co_loaded_1e_9_mn']} ({row['co_loaded_0_01_mn']})"
        print(f"{model:40} {display_number(row['joint_nrmse']):>11} {count:>14} "
              f"{display_number(row['post_stop_change_mn']):>14}")
    print("Co-loading thresholds are 1e-9 mN and 0.01 mN per face, across 20 moving reversal frames.")
    flow = scores[REJUVENATION]
    print(f"The flow-rejuvenated reference has {flow['reduction_vs_classical_pct']:.1f}% lower joint error than classical "
          f"3D-RFT and {flow['reduction_vs_baseline_pct']:.1f}% lower than baseline MIM-RFT.")
    print(f"Slow-reversal end N- (mN): DEM {result['slow_end_dem_n_minus_mn']:.2f}, "
          f"wake with rejuvenation {result['slow_end_wake_rejuvenation_n_minus_mn']:.2f}.")
    rate = result["matched_reversal"][DEM]["mean_fast_minus_slow_n_minus_mn"]
    print(f"Measured fast minus slow N- at five matched travels: {rate:+.3f} mN on average.")
    for name in ("slow_crossing", "fast_crossing"):
        dem = scores[DEM][name]
        retention = scores[RETENTION][name]
        combined = scores[COMBINED][name]
        print(f"{name.replace('_', ' ').capitalize()} (travel in mm, moment in uN m): "
              f"DEM ({dem['travel_mm']:.3f}, {dem['pitch_moment_un_m']:.3f}), "
              f"retention ({retention['travel_mm']:.3f}, {retention['pitch_moment_un_m']:.3f}), "
              f"combined ({combined['travel_mm']:.3f}, {combined['pitch_moment_un_m']:.3f}).")
    print("One prepared DEM bed (n=1), with shared-bed condition branches and 50 ms output spacing.")
    print("The saved frames resolve the sampled co-loading and bracketed crossing; the initial unloading slope is unresolved.")
    if result["regenerated_trajectory_count"]:
        print(f"Regenerated {result['regenerated_trajectory_count']} predictions from commands and fixed parameters.")
        print("Validated predicted resultants, crossing brackets, figure curves and the published scorecard.")
    else:
        print("Verified the published scorecard by re-scoring the archived resultants and the analytical classical reference.")


def write_table(path: Path, scores) -> None:
    columns = ("joint_nrmse", "co_loaded_1e_9_mn", "co_loaded_0_01_mn", "post_stop_change_mn")
    crossing_columns = ("travel_mm", "pitch_moment_un_m")
    with path.open("w", encoding="ascii", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["model", *columns, *(f"{speed}_crossing_{column}"
                                             for speed in ("slow", "fast") for column in crossing_columns)])
        for model, row in scores.items():
            values = [row[column] for column in columns]
            for speed in ("slow", "fast"):
                event = row[f"{speed}_crossing"] or {}
                values.extend(event.get(column) for column in crossing_columns)
            table.writerow([model, *values])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write the figure, score table and JSON details to this directory.")
    parser.add_argument("--rescore-only", action="store_true", help="Use the archived numerical outputs for a fast score check.")
    args = parser.parse_args()
    result, curves = compute(rescore_only=args.rescore_only)
    print_results(result)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        draw_figure(args.output_dir / "fig8.png", result, curves)
        write_table(args.output_dir / "supplementary_table_3.csv", result["scores"])
        with (args.output_dir / "fixed_parameter_evaluation.json").open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
