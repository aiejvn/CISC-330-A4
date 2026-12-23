# CISC/CMPE 330 Assignment 4: Gamma Knife Radiosurgery Treatment Planning

Code for Task 1 (Gamma Knife to MRI transform), Task 2 (effective dose rate), Task 3 (DAF table),
Task 4 (RDF table), Task 5 (beam directions), Task 6 (skin entry points), Task 7 (beam safety),
Task 13 (dose distribution checked against the three treatment goals) and Task 14 (iterative forward planning).

## Running the code

Needs Python 3 with numpy, matplotlib and openpyxl (`python3 -m pip install numpy matplotlib openpyxl`).
openpyxl reads the Excel file of beam directions.
Run everything from inside this folder:

```
bash run_tests.sh                             # all tests and outputs
```

or run one test or task on its own, for example:

```
python3 -B tests/test_task7_beam_safety.py
python3 -B run_task7_beam_safety.py
```

On Windows, run the scripts listed in `run_tests.sh` one at a time, with `python` instead of
`python3`. `-B` stops Python from creating `__pycache__` folders.

Each test prints its checks and ends with `ALL CHECKS PASSED` or `SOME CHECKS FAILED`. All
printouts, tables and figures are saved in `outputs/`.

## Files

| File | Contents |
|---|---|
| `config.py` | shared constants: fiducial box, fiducials, PTV, OAR, head, dose values, DAF and RDF corner points, beam file, beam radius |
| `data/Gamma_Knife_201_Beam_Directions_Longitude_Latitude.xlsx` | the 201 beam directions from the assignment |
| `geometry.py` | vectors, 4x4 transformations, frame from three points, distance of a point from a line, line and ellipsoid |
| `registration.py` | Task 1: `gk_to_mri_transform`, `diagonal_point_gk`, `distances_from_rods` |
| `dose_tables.py` | Tasks 2 to 4: `effective_dose_rate`, `daf_table`, `rdf_table`, `lookup` |
| `beams.py` | Tasks 5 and 6: `load_beams`, `beam_directions`, `source_positions`, `skin_entry_points` |
| `beam_safety.py` | Task 7: `intersection_volume`, `beam_safety`, `safety_ranking`, `initial_beam_mask`, `unblock_least_unsafe` |
| `plot_style.py` | colors and settings shared by all figures |
| `run_task1_transform.py` to `run_task7_beam_safety.py` | make the tables and figures of Tasks 1 to 7 |
| `dose_figures.py` | Tasks 13 and 14: `ptv_coverage_figure`, `falloff_figure`, `oar_sparing_figure`, one figure per treatment goal for any plan (give it the plan's dose rate function and `T_rad`) |
| `run_task13_visualizations.py` | Task 13: the first plan (30 mm, 122 beams on), `T_rad` set so the coldest PTV point gets 40 Gy, checked against the three goals |
| `planning.py` | Task 14: forward planning with the five measures of the assignment, cheapest first: `T_rad`, blocking, multiple fractions, multiple isocenters, beam diameter (`forward_plan`, `Goals`, `make_shot`) |
| `run_task14_forward_planning.py` | Task 14: forward planning from a failing baseline (34 mm first plan, `T_rad` = 95 min): time and blocking stall, the costly steps are tried in order, and step 5 (32 mm) repairs it |
| `tests/checks.py` | the PASS/FAIL helper used by all tests |
| `tests/test_utilities.py` | tests of `geometry.py` |
| `tests/test_task1_transform.py` to `tests/test_task7_beam_safety.py` | tests of Tasks 1 to 7, with the cases worked out on paper |
| `run_tests.sh` | runs all tests and outputs |

## Conventions

- Lengths are in mm, angles in degrees, dose in Gy and time in minutes.
- Frames: `gk` is the Gamma Knife frame F_GK and `mri` the MRI frame F_MRI. From Task 2 on they
  coincide, as the assignment sets up.
- `F_a_from_b` is the 4x4 transformation from frame b to frame a, so `p_mri = F_mri_from_gk p_gk`.
  Points get the whole transformation, directions only its rotation.
- Beams are arrays of 201 in the order of the Excel file, with its beam IDs (A01 to E35: ring A at
  84 deg to ring E at 54 deg). `u` points from the source toward the isocenter.
- A beam mask is an array of 201 booleans: True = beam on, False = blocked.
- Values not given in the assignment text, all in `config.py`: the Co-60 half-life of 5.27 years
  (course slides) and DAF past 170 mm, where the DAF graph of the assignment ends (the same straight
  line, 0 at 220 mm).
- Beam size: the beam diameter starts at 30 mm, the PTV diameter, so `BEAM_RADIUS_mm = 15`. Task 14
  adjusts it in 2 mm steps. The RDF graph of the assignment is for the 30 mm beam, and `rdf_table`
  stretches it along r for another beam radius.

## Using Tasks 2 to 7 in Tasks 8 to 14

```python
import config
from dose_tables import effective_dose_rate, daf_table, rdf_table, lookup
from beams import load_beams, beam_directions, source_positions, skin_entry_points
from beam_safety import beam_safety, safety_ranking, initial_beam_mask, unblock_least_unsafe

D0 = effective_dose_rate(config.D0_NOM_Gy_per_min, config.SERVICE_TIME_years, config.CO60_HALF_LIFE_years)
DAF, RDF = daf_table(), rdf_table()
beam_ids, polar_deg, longitude_deg = load_beams()       # "A01" to "E35", source angles in deg
u = beam_directions(polar_deg, longitude_deg)           # (201, 3)
E, t1 = skin_entry_points(source_positions(u), u)       # skin entry point of every beam, (201, 3)
h, V = beam_safety(u)                                   # OAR distance and intersection volume of every beam
ranking = safety_ranking(h, V)                          # beam indices, safest first
mask = initial_beam_mask(V)                             # the first plan
mask = unblock_least_unsafe(V, ranking, k)              # the first plan plus the k least unsafe beams

# Another beam diameter, for example 28 mm: both the blocked beams and the RDF change.
h, V = beam_safety(u, r_beam_mm=14.0)
RDF = rdf_table(beam_radius_mm=14.0)

DAF_value = lookup(DAF, depth_mm)                       # both take one number or an array,
RDF_value = lookup(RDF, r_mm)                           # and give 0 outside the table
```

`geometry.distance_point_from_line(A, P, v)` is the point-to-line distance of the Math Primer. It
takes many points or many directions at once.

## Outputs

`outputs/` holds the test printouts (`test_*.txt`), the tables and results of each task
(`task1_transform.txt`, `task2_dose_rate.txt`, `task3_daf_table.txt`, `task4_rdf_table.txt`,
`task5_beam_directions.txt`, `task6_skin_entry.txt`, `task7_beam_safety.txt`) and the figures
(`task1_fiducial_box.png`, `task3_daf.png`, `task4_rdf.png`, `task5_beams.png`, `task6_skin_entry.png`,
`task7_beam_safety.png`).

Task 13 saves `task13_visualizations.txt` and one figure per goal (`task13_ptv_coverage.png`,
`task13_falloff.png`, `task13_oar_sparing.png`). Task 14 saves the log of every iteration
(`task14_forward_planning.txt`), the evolution of the plan (`task14_evolution.png`) and the same three
figures for the repaired 32 mm plan (`task14_ptv_coverage.png`, `task14_falloff.png`, `task14_oar_sparing.png`).
Both import `run_task12_design.py` for its sampling functions, which reruns Task 12 first.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
