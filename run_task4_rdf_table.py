"""
run_task4_rdf_table.py - Task 4: print the RDF lookup table and draw it on both sides of the
beam center, like the RDF graph of the assignment.
Saves outputs/task4_rdf_table.txt and outputs/task4_rdf.png.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import config
import plot_style as style
from dose_tables import rdf_table

radii, values = rdf_table()
lines = [f"Task 4: RDF lookup table of the {2 * config.BEAM_RADIUS_mm:g} mm beam, {config.RDF_TABLE_STEP_mm} mm spacing, {len(radii)} entries",
         "radial distance (mm)   RDF"]
lines += [f"{radius:10.1f}       {value:.4f}" for radius, value in zip(radii, values)]
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task4_rdf_table.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(np.concatenate([-radii[::-1], radii]), np.concatenate([values[::-1], values]), ".",
        color=style.TABLE_COLOR, markersize=4, label=f"lookup table, every {config.RDF_TABLE_STEP_mm:g} mm")
corners = np.array([-22.5, -7.5, 7.5, 22.5])
ax.plot(corners, [0, 1, 1, 0], "x", color=style.ASSIGNMENT_POINT_COLOR, markersize=9, mew=2,
        label="values given in the assignment")
for side in (-1, 1):
    ax.axvline(side * config.BEAM_RADIUS_mm, color=style.ROD_COLOR, linestyle=":", linewidth=1.2,
               label="half dose, $r = \\pm 15$ mm" if side == 1 else None)
ax.set_xlabel("radial distance from the beam center r (mm)")
ax.set_ylabel("RDF(r)")
ax.set_ylim(0, 1.08)
ax.grid(alpha=0.3)
ax.legend(loc="lower center", fontsize=8)
style.save_figure(fig, "task4_rdf")
