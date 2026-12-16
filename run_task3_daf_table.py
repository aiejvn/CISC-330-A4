"""
run_task3_daf_table.py - Task 3: print the DAF lookup table and draw it over the assignment's points.
Saves outputs/task3_daf_table.txt and outputs/task3_daf.png.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import matplotlib.pyplot as plt
import config
import plot_style as style
from dose_tables import daf_table

depths, values = daf_table()
lines = [f"Task 3: DAF lookup table, {config.DAF_TABLE_STEP_mm} mm spacing, {len(depths)} entries",
         "depth from skin (mm)   DAF"]
lines += [f"{depth:10.1f}       {value:.4f}" for depth, value in zip(depths, values)]
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task3_daf_table.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

GRAPH_END_mm = 170.0         # where the DAF graph of the assignment ends (DAF 0.25)
fig, ax = plt.subplots(figsize=(6.5, 3.2))
inside_graph = depths <= GRAPH_END_mm
ax.plot(depths[inside_graph], values[inside_graph], ".", color=style.TABLE_COLOR, markersize=3,
        label=f"lookup table, every {config.DAF_TABLE_STEP_mm:g} mm")
ax.plot(depths[~inside_graph], values[~inside_graph], ".", color=style.EXTENSION_COLOR, markersize=3,
        label="past 170 mm: the same line continued to 0")
ax.plot([0, 20, 120], [0.5, 1.0, 0.5], "x", color=style.ASSIGNMENT_POINT_COLOR, markersize=9, mew=2,
        label="values given in the assignment")
ax.set_xlabel("depth from skin d (mm)")
ax.set_ylabel("DAF(d)")
ax.set_ylim(0, 1.08)
ax.grid(alpha=0.3)
ax.legend(loc="upper right")
style.save_figure(fig, "task3_daf")
