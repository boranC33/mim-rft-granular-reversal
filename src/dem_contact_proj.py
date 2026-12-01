"""Recompute the embedded planar contact projection for Fig. 6."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from openpyxl import load_workbook


DATA = Path(__file__).resolve().parents[1] / "data"
PROJECTION = DATA / "dem_projection"
WORKBOOK = DATA / "source_data" / "Source Data Fig6_DEM_TwoFace_Loading.xlsx"
EMBEDMENT_MM = 5.0
POSITION_TOL_MM = 1e-8
NORMAL_TOL = 1e-9
CHECK_NORMAL_TOL = 1e-6
FACE_SIGNS = {"minus_x": 1, "plus_x": -1}


def require_equal(actual, reference, label):
    if isinstance(reference, dict):
        if actual.keys() != reference.keys():
            raise ValueError(f"{label}: field names differ")
        for name in reference:
            require_equal(actual[name], reference[name], f"{label}.{name}")
        return
    if isinstance(reference, (list, tuple)):
        if len(actual) != len(reference):
            raise ValueError(f"{label}: sequence lengths differ")
        for index, (value, expected) in enumerate(zip(actual, reference)):
            require_equal(value, expected, f"{label}[{index}]")
        return
    if isinstance(reference, float):
        equal = math.isclose(actual, reference, rel_tol=1e-12, abs_tol=1e-12)
    else:
        equal = actual == reference
    if not equal:
        raise ValueError(f"{label}: calculated {actual!r}, expected {reference!r}")


def read_inputs(folder):
    contacts = folder / "plate_contacts.csv"
    geometry = folder / "wide_face_loads.json"
    reference_file = folder / "embedded_planar_projection.json"
    reference = json.loads(reference_file.read_text(encoding="utf-8-sig"))
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (contacts, geometry)
    }
    require_equal(hashes, reference["input_sha256"], "Projection input checksums")
    snapshot = json.loads(geometry.read_text(encoding="utf-8-sig"))
    with contacts.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    contact_ids = {row["native_contact_row"] for row in rows}
    require_equal(len(rows), snapshot["plate_contact_count"], "Contact count")
    require_equal(len(contact_ids), len(rows), "Unique contact row count")
    return rows, snapshot, reference


def project_resultant(contacts, sign, z_bottom, z_center):
    signed_fx = math.fsum(fx for _, _, z, fx in contacts)
    height = math.fsum((z - z_bottom) * fx for _, _, z, fx in contacts) / signed_fx
    # The projected force is horizontal and mN mm equals microN m.
    moment = math.fsum((z - z_center) * fx for _, _, z, fx in contacts)
    return signed_fx, sign * signed_fx, height, moment


def project_face(rows, snapshot, face, direction_tol):
    sign = FACE_SIGNS[face]
    bottom, top = snapshot["plate_bounds_mm"]
    z_bottom, z_center = bottom[2], snapshot["com_mm"][2]
    assigned, retained, perimeter = [], [], []
    outside = oblique = 0
    for row in rows:
        if row["used_broad_face"] != face:
            continue
        row_id = int(row["native_contact_row"])
        y, z = float(row["y_mm"]), float(row["z_mm"])
        fx, fy, fz = (float(row[f"normal_{axis}_mN"]) for axis in "xyz")
        if row["face_set"] != face or sign * fx <= 0:
            raise ValueError(f"Inconsistent assignment or normal force at contact {row_id}")
        assigned.append((row_id, y, z, fx))
        if not z_bottom - POSITION_TOL_MM <= z <= z_bottom + EMBEDMENT_MM + POSITION_TOL_MM:
            outside += 1
            continue
        if math.hypot(fy, fz) > direction_tol * abs(fx):
            oblique += 1
            continue
        retained.append((row_id, y, z, fx))
        edge_distance = min(abs(y - bottom[1]), abs(y - top[1]), abs(z - bottom[2]), abs(z - top[2]))
        if edge_distance <= POSITION_TOL_MM:
            perimeter.append(row_id)

    full = project_resultant(assigned, sign, z_bottom, z_center)
    expected = snapshot["faces"][face]
    require_equal(len(assigned), expected["contacts"], f"{face} full-height count")
    require_equal(full, tuple(expected[key] for key in (
        "signed_fx_mN", "load_mN", "height_above_bottom_mm", "moment_y_uNm"
    )), f"{face} full-height resultant")
    if perimeter:
        raise ValueError(f"{face} contains retained perimeter contacts: {perimeter}")

    signed_fx, compressive_load, height, moment = project_resultant(
        retained, sign, z_bottom, z_center
    )
    return {
        "assigned_full_height_count": len(assigned),
        "excluded_by_elevation_count": outside,
        "excluded_by_normal_direction_after_elevation_filter_count": oblique,
        "retained_count": len(retained),
        "signed_Fx_mN": signed_fx,
        "compressive_load_mN": compressive_load,
        "force_weighted_height_above_bottom_mm": height,
        "My_from_horizontal_normal_force_about_plate_com_uNm": moment,
        "retained_native_contact_rows": [item[0] for item in retained],
        "retained_rows_on_geometric_face_perimeter_within_position_tol": perimeter,
    }, (assigned, retained)


def project(rows, snapshot):
    faces, contact_sets = {}, {}
    for face in FACE_SIGNS:
        faces[face], contact_sets[face] = project_face(rows, snapshot, face, NORMAL_TOL)
        relaxed, _ = project_face(rows, snapshot, face, CHECK_NORMAL_TOL)
        require_equal(relaxed, faces[face], f"{face} direction tolerance sensitivity")
    z_bottom = snapshot["plate_bounds_mm"][0][2]
    return {
        "retraction_travel_mm": snapshot["dwell_to_return_mm"],
        "bottom_elevation_mm": z_bottom,
        "reference_surface_elevation_mm": z_bottom + EMBEDMENT_MM,
        "nominal_embedment_mm": EMBEDMENT_MM,
        "center_of_mass_elevation_mm": snapshot["com_mm"][2],
        "elevation_and_perimeter_position_tolerance_mm": POSITION_TOL_MM,
        "relative_tolerance": NORMAL_TOL,
        "same_membership_checked_at_relative_tolerance": CHECK_NORMAL_TOL,
        "total_plate_contacts": len(rows),
        "faces": faces,
        "net_Fx_mN": math.fsum(item["signed_Fx_mN"] for item in faces.values()),
        "net_My_from_horizontal_normal_force_about_plate_com_uNm": math.fsum(
            item["My_from_horizontal_normal_force_about_plate_com_uNm"] for item in faces.values()
        ),
    }, contact_sets


def check_workbook(result, contact_sets, snapshot, path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        summary = workbook["Summary_metrics"].iter_rows(min_row=2, values_only=True)
        tables = [(full, embedded) for _, full, embedded, _ in summary]
        height_key = "force_weighted_height_above_bottom_mm"
        faces = result["faces"]
        minus, plus = faces["minus_x"], faces["plus_x"]
        expected = [(result[name], result[name]) for name in (
            "retraction_travel_mm", "bottom_elevation_mm", "reference_surface_elevation_mm",
            "center_of_mass_elevation_mm",
        )]
        for face, outcome in faces.items():
            full = snapshot["faces"][face]
            for full_key, embedded_key in (
                ("contacts", "retained_count"), ("load_mN", "compressive_load_mN"),
                ("signed_fx_mN", "signed_Fx_mN"), ("height_above_bottom_mm", height_key),
            ):
                expected.append((full[full_key], outcome[embedded_key]))
            contact_sheet = workbook[f"Panel_c_{face}_contacts"]
            membership = {
                row[0]: bool(row[-1])
                for row in contact_sheet.iter_rows(min_row=2, values_only=True)
            }
            selected_ids = set(outcome["retained_native_contact_rows"])
            require_equal({item[0]: item[0] in selected_ids for item in contact_sets[face][0]},
                          membership, f"Fig. 6c {face} membership")
        expected.extend([
            (snapshot["delta_z_right_minus_left_mm"], plus[height_key] - minus[height_key]),
            (snapshot["sum_fx_mN"], result["net_Fx_mN"]),
            (snapshot["sum_my_uNm"], result["net_My_from_horizontal_normal_force_about_plate_com_uNm"]),
        ])
        require_equal(expected, tables, "Fig. 6 summary")

        profiles = workbook["Panel_d_depth_profile"].iter_rows(min_row=2, values_only=True)
        z_bottom = result["bottom_elevation_mm"]
        for low, high, *reference in profiles:
            calculated = [
                FACE_SIGNS[face] * math.fsum(fx for _, _, z, fx in contacts if low <= z - z_bottom < high)
                for face in FACE_SIGNS
                for contacts in reversed(contact_sets[face])
            ]
            require_equal(calculated, reference, f"Fig. 6d depth bin [{low}, {high}) mm")
    finally:
        workbook.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path for calculated JSON")
    args = parser.parse_args()
    rows, snapshot, reference = read_inputs(PROJECTION)
    result, contact_sets = project(rows, snapshot)
    for name, value in result.items():
        require_equal(value, reference[name], name)
    check_workbook(result, contact_sets, snapshot, WORKBOOK)

    minus, plus = (result["faces"][face] for face in FACE_SIGNS)
    print(f"Fig. 6: reversal travel = {result['retraction_travel_mm']:.6f} mm")
    print(f"  N_- = {minus['compressive_load_mN']:.6f} mN ({minus['retained_count']} contacts)")
    print(f"  N_+ = {plus['compressive_load_mN']:.6f} mN ({plus['retained_count']} contacts)")
    height = "force_weighted_height_above_bottom_mm"
    print(f"  z_cp,- = {minus[height]:.6f} mm; z_cp,+ = {plus[height]:.6f} mm above bottom")
    print(f"  F_x,n = {result['net_Fx_mN']:+.6f} mN")
    print(f"  M_y,n = {result['net_My_from_horizontal_normal_force_about_plate_com_uNm']:+.6f} uN m")
    print("  Same retained rows at normal tolerances 1e-9 and 1e-6; zero retained perimeter contacts.")
    print("  Contact memberships, projected resultants and all 12 depth bins match Source Data.")

    if args.output:
        candidates = (*PROJECTION.iterdir(), WORKBOOK)
        if args.output.resolve() in {path.resolve() for path in candidates}:
            raise ValueError("Choose an output path outside the input files")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
