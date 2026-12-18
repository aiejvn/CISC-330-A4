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
from beams import load_beams, beam_directions, source_positions

beam_ids, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
sources = source_positions(u)
iso = config.ISOCENTER_mm
rings = np.array([beam_id[0] for beam_id in beam_ids])

lines = ["Task 5: unit direction u of each beam's central line (from the source toward the isocenter)",
         "beam  polar (deg)  longitude (deg)       u_x       u_y       u_z"]
u_rounded = np.round(u, 5) + 0.0           # + 0.0 prints -0.00000 as 0.00000
lines += [f"{beam_ids[j]:>4s}  {polar_deg[j]:10.1f}  {longitude_deg[j]:14.2f}  "
          f"{u_rounded[j, 0]:9.5f} {u_rounded[j, 1]:9.5f} {u_rounded[j, 2]:9.5f}" for j in range(len(u))]
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task5_beam_directions.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines[:6] + ["  ..."]))

fig = plt.figure(figsize=(11, 4.8))
ax = fig.add_subplot(1, 2, 1, projection="3d")
for j in range(len(u)):
    ax.plot(*np.array([sources[j], iso]).T, color=style.RING_COLORS[rings[j]], linewidth=0.6, alpha=0.8)
style.draw_head(ax)
style.draw_sphere(ax, config.PTV_CENTER_mm, config.PTV_RADIUS_mm, style.PTV_COLOR, alpha=0.6)
style.equal_3d_axes(ax, np.vstack([sources, iso]))
ax.view_init(elev=22, azim=-60)
ax.set_title("(a) Beams from their sources to the isocenter")

ax2 = fig.add_subplot(1, 2, 2)
for ring in sorted(style.RING_COLORS):
    on_ring = rings == ring
    ax2.plot(sources[on_ring, 0], sources[on_ring, 1], "o", color=style.RING_COLORS[ring], markersize=4,
             label=f"ring {ring}, polar angle {polar_deg[on_ring][0]:g}° ({np.sum(on_ring)} beams)")
ax2.plot(*iso[:2], "+", color=style.PTV_COLOR, markersize=10, mew=2, label="isocenter")
ax2.set_aspect("equal")
ax2.set_xlabel("x (mm), patient right")
ax2.set_ylabel("y (mm), anterior")
ax2.set_title("(b) Sources seen from above")
ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.tight_layout(w_pad=5)
style.save_figure(fig, "task5_beams")
