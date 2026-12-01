"""Run the six numerical reproduction checks in figure order."""

from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    ("Fig. 2", "lcp_solver.py"),
    ("Fig. 3", "two_axis_phase_map.py"),
    ("Fig. 4", "deborah_rate.py"),
    ("Fig. 6", "dem_contact_proj.py"),
    ("Fig. 8 and Supplementary Table 3", "fixed_param_eval.py"),
    ("Fig. 9 and Supplementary Note 2", "footpad_calibration.py"),
)


def main():
    outcomes = []
    for figure, filename in CHECKS:
        script = Path("src") / filename
        print(f"\n=== {figure} | {script.as_posix()} ===", flush=True)
        start = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-u", str(script)],
            cwd=ROOT,
            check=False,
        )
        outcomes.append((filename, result.returncode, time.monotonic() - start))

    print("\nReproduction checks")
    for filename, code, seconds in outcomes:
        state = "PASS" if code == 0 else "FAIL"
        print(f"  {state} {filename} | exit {code} | {seconds:.2f} s")
    passed = sum(code == 0 for _, code, _ in outcomes)
    print(f"\n{passed}/{len(outcomes)} modules passed.")
    return int(passed != len(outcomes))


if __name__ == "__main__":
    sys.exit(main())
