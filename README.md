# Memory-coupled resistive force theory for granular motion reversal

This repository accompanies the *Nature Communications* manuscript
**Memory-coupled resistive force theory for force–torque decoupling during granular motion reversal**.
The model couples unilateral contact on two plate faces, delayed viscoelastic recovery,
and evolving plastic contact boundaries. During reversal, different pressure centers
can produce a pitching couple even when the opposing normal loads balance. The wake
profile and depth-dependent stiffness govern the sign of that couple. The code also
reproduces the predicted competition between hold duration and reversal speed.

## Install and run

Use Python 3.11 or newer. The minimum package versions in `requirements.txt`
were verified with Python 3.13.9.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_all_checks.py
```

On Windows PowerShell, use `python -m venv .venv` and run the last two commands
with `.\.venv\Scripts\python.exe` in place of `python`.
Each check resolves the supplied data relative to the repository and verifies
its calculation against the corresponding source tables. The default commands
print numerical checks and exit with a nonzero status if a check fails.

| Figure | What is reproduced | Standalone command |
| --- | --- | --- |
| Fig. 2 | Coupled 12-strip backward-Euler integration, symmetric positive definite (SPD) linear complementarity problem (LCP), and the equal-load crossing | `python src/lcp_solver.py` |
| Fig. 3 | Complete 441-point wake-length and compliance phase map on `(gamma_L, beta)` and midpoint refinement at 6, 12, 24, and 48 strips per face | `python src/two_axis_phase_map.py` |
| Fig. 4 | Analytical initial unloading-slope divergence, paired reversal traces, and the refined long-hold crossover | `python src/deborah_rate.py` |
| Fig. 6 | Full-height and embedded planar projections, contact membership, resultants and elevation bins | `python src/dem_contact_proj.py` |
| Fig. 8 and Supplementary Table 3 | Fixed-parameter representative-model integration, native-frame force and moment scoring, and constitutive ablations | `python src/fixed_param_eval.py` |
| Fig. 9 and Supplementary Note 2 | Smooth calibration and fixed-parameter transfer to Domed and Spiked footpads | `python src/footpad_calibration.py` |

Optional output commands write to a directory ignored by Git.

```sh
python src/two_axis_phase_map.py --output outputs/phase_map.csv
python src/deborah_rate.py --plot outputs/deborah_rate.png
python src/dem_contact_proj.py --output outputs/dem_projection.json
python src/fixed_param_eval.py --output-dir outputs/fixed_param
python src/footpad_calibration.py --output-dir outputs/footpad
```

## Data

| Path | Contents |
| --- | --- |
| `data/source_data/` | Nine Source Data workbooks for Figs. 2–9 and Supplementary Fig. 2. Sheet names, cell values and cell types match the manuscript data release. |
| `data/dem_projection/` | Contact rows, geometry and full-height loads, and the reference embedded planar reduction for Fig. 6. The latter binds the released inputs by SHA-256. |
| `data/fixed_param/` | Compact inputs for representative-model integration and native-frame verification of Fig. 8 and Supplementary Table 3. |
| `data/footpad/` | Per-trial normalized hold samples and force anchors for the Smooth fit and the Domed and Spiked transfer checks. |

The deposited workbooks contain the numerical panels and source tables.
The figure scripts use those tables together with the reduced inputs above.
Consult the manuscript's Data availability and Code availability statements for
the complete simulation and experimental archive details.

- For Fig. 8, `model_inputs.json` supplies the piecewise motion commands and
  calibrated strip parameters. `sampled_resultants.csv` provides the DEM observations
  and archived predictions at saved frame times. `reversal_crossing_brackets.csv`
  records the adjacent solver steps used to verify each candidate equal-load crossing.
  The default command regenerates the predictions. Use `--rescore-only` to score
  the archived resultants directly.
- For Fig. 9, `hold_samples.csv` contains elapsed time from peak compression and
  compression normalized by that peak, with an identifier for each bed.
  `force_anchors.json` contains the compression and drag amplitudes for the
  aggregate waveform comparisons and the measured inputs for the single imputed
  pre-drag compression value.

## Scope of the checks

- The two-axis calculations and rate comparisons in Figs. 2–4 use the reference
  plate and prescribed prestates in Methods. The Fig. 4b workbook uses interpolation
  from separate time grids. The small long-hold onset lobe in the text is resolved
  on successively finer shared travel grids.
- The Fig. 6 planar moment is the moment about the plate center of mass of the
  projected horizontal normal forces within the nominal 5 mm embedment. The
  selected snapshot is at 0.600 mm of reversal on the full-return trajectory.
- The eight split-face DEM protocols share one prepared bed (`n = 1`).
  Soft braking, stopping and reversal records used for fixed-parameter scoring
  were saved at 50 ms intervals. The initial unloading-slope divergence remains
  a theoretical prediction at that sampling interval. The script evaluates the
  eight representative models in Supplementary Table 3 on the held-out protocols.
- The footpad experiment covers a 90-degree direction switch from vertical
  indentation, through a fixed-pose hold, to unidirectional horizontal drag.
  Calibration uses ten freshly prepared Smooth beds. Transfer uses ten Domed
  and ten Spiked beds with the Smooth fit held fixed. Waveform comparisons use
  conditional travel estimated from the nominal 20 mm/s drag command.
  Measuring the plate's intrinsic pitching couple at footpad scale requires
  horizontal reversal, synchronized displacement and a calibrated sensor-to-sole transform.

## Citation and contact

Bo-ran Cai et al. *Memory-coupled resistive force theory for force–torque decoupling
during granular motion reversal*. Nature Communications manuscript. Cite the
paper and the versioned repository archive when reusing the code or data.

| Field | Value |
| --- | --- |
| Code author & contact | Bo-ran Cai (boran33@foxmail.com) |
| Repository | https://github.com/boranC33/mim-rft-granular-reversal |
| Versioned archive DOI | To be assigned upon acceptance |

The software is distributed under the [MIT License](LICENSE).
