"""
run_task13_visualizations.py - Task 13: visualize the three treatment constraints for the initial plan
(PTV coverage, dose fall-off, OAR sparing), one figure each.
Saves outputs/task13_visualizations.txt and outputs/task13_{ptv_coverage,falloff,oar_sparing}.png.

Importing run_task12_design reruns Task 12 first (accepted by the group).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import config
from dose import point_dose_all_beams
from run_task12_design import sample_sphere_points, sample_sphere_shell, S, E, u, mask_init, D0, DAF, RDF
from dose_figures import ptv_coverage_figure, falloff_figure, oar_sparing_figure

SPACING_mm = 1.0  # 2 mm for testing, 1 mm for the final figures
PLAN = "initial plan"


def dose_rate(points):
    """Dose rate (Gy/min) of the initial plan: all beams that miss the OAR."""
    return point_dose_all_beams(points, S, E, u, mask_init, D0, 1.0, DAF, RDF)


# T_rad: the coldest PTV point gets exactly D100, no more dose than necessary. The coldest point is on the
# PTV surface, which the grid only touches in a few places, so surface points are added to the grid.
ptv_check = np.vstack([sample_sphere_points(config.PTV_CENTER_mm, config.PTV_RADIUS_mm, SPACING_mm),
                       sample_sphere_shell(config.PTV_CENTER_mm, config.PTV_RADIUS_mm, SPACING_mm)])
min_rate = np.min(dose_rate(ptv_check))
T_rad = config.D100_Gy / min_rate

lines = [
    "Task 13: treatment constraints for the initial plan",
    "",
    f"Grid spacing = {SPACING_mm:g} mm, {int(np.sum(mask_init))} active beams",
    f"T_rad = D100 / min PTV dose rate = {config.D100_Gy:g} / {min_rate:.6f} = {T_rad:.3f} min",
    "",
]
lines += ptv_coverage_figure(dose_rate, T_rad, PLAN, "task13_ptv_coverage", SPACING_mm) + [""]
lines += falloff_figure(dose_rate, T_rad, PLAN, "task13_falloff", SPACING_mm) + [""]
lines += oar_sparing_figure(dose_rate, T_rad, PLAN, "task13_oar_sparing", SPACING_mm)

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task13_visualizations.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
