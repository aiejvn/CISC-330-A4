"""
run_task5_beam_directions.py - Task 5: the unit direction of all 201 beams, as a table and a figure.
Saves outputs/task5_beam_directions.txt and outputs/task5_beams.png.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import config
import plot_style as style
from beams import beam_directions, source_positions

u, polar_deg, azimuth_deg = beam_directions()
sources = source_positions(u)
iso = config.ISOCENTER_mm

lines = ["Task 5: unit direction u of each beam's central line (from the source toward the isocenter)",
         "beam  polar (deg)  azimuth (deg)       u_x       u_y       u_z"]
u_rounded = np.round(u, 5) + 0.0           # + 0.0 prints -0.00000 as 0.00000
lines += [f"{j + 1:4d}  {polar_deg[j]:10.1f}  {azimuth_deg[j]:12.2f}  {u_rounded[j, 0]:9.5f} {u_rounded[j, 1]:9.5f} {u_rounded[j, 2]:9.5f}"
          for j in range(len(u))]
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task5_beam_directions.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines[:6] + ["  ..."]))

ring_index = np.array([[ring["polar_deg"] for ring in config.BEAM_RINGS].index(p) for p in polar_deg])
fig = plt.figure(figsize=(11, 4.8))
ax = fig.add_subplot(1, 2, 1, projection="3d")
for j in range(len(u)):
    ax.plot(*np.array([sources[j], iso]).T, color=style.RING_COLORS[ring_index[j]], linewidth=0.6, alpha=0.8)
style.draw_head(ax)
style.draw_sphere(ax, config.PTV_CENTER_mm, config.PTV_RADIUS_mm, style.PTV_COLOR, alpha=0.6)
style.equal_3d_axes(ax, np.vstack([sources, iso]))
ax.view_init(elev=22, azim=-60)
ax.set_title("(a) Beams from their sources to the isocenter")

ax2 = fig.add_subplot(1, 2, 2)
for k, ring in enumerate(config.BEAM_RINGS):
    on_ring = ring_index == k
    ax2.plot(sources[on_ring, 0], sources[on_ring, 1], "o", color=style.RING_COLORS[k], markersize=4,
             label=f"polar angle {ring['polar_deg']:g}° ({np.sum(on_ring)} beams)")
ax2.plot(*iso[:2], "+", color=style.PTV_COLOR, markersize=10, mew=2, label="isocenter")
ax2.set_aspect("equal")
ax2.set_xlabel("x (mm), patient right")
ax2.set_ylabel("y (mm), anterior")
ax2.set_title("(b) Sources seen from above")
ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.tight_layout(w_pad=5)
style.save_figure(fig, "task5_beams")
