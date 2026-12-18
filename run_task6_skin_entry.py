"""
run_task6_skin_entry.py - Task 6: the skin entry point of all 201 beams, as a table and a figure.
Saves outputs/task6_skin_entry.txt and outputs/task6_skin_entry.png.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import config
import plot_style as style
from beams import load_beams, beam_directions, source_positions, skin_entry_points

beam_ids, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
E, t1 = skin_entry_points(source_positions(u), u)

lines = ["Task 6: skin entry point E of each beam (where its central line first meets the head ellipsoid)",
         "beam  polar (deg)  longitude (deg)       E_x       E_y       E_z   source to skin t1 (mm)"]
lines += [f"{beam_ids[j]:>4s}  {polar_deg[j]:10.1f}  {longitude_deg[j]:14.2f}  {E[j, 0]:9.2f} {E[j, 1]:9.2f} {E[j, 2]:9.2f}"
          f"   {t1[j]:9.2f}" for j in range(len(u))]
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task6_skin_entry.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines[:6] + ["  ..."]))

rings = np.array([beam_id[0] for beam_id in beam_ids])
fig = plt.figure(figsize=(12, 5.2))

# (a) All entry points on the head, with each beam from its entry point to the isocenter.
ax = fig.add_subplot(1, 2, 1, projection="3d")
style.draw_head(ax)
for j in range(len(u)):
    ax.plot(*np.array([E[j], config.ISOCENTER_mm]).T, color=style.RING_COLORS[rings[j]], linewidth=0.5, alpha=0.6)
for ring in sorted(style.RING_COLORS):
    on_ring = rings == ring
    ax.scatter(*E[on_ring].T, color=style.RING_COLORS[ring], s=10, depthshade=False,
               label=f"ring {ring}, polar angle {polar_deg[on_ring][0]:g}°")
style.draw_sphere(ax, config.PTV_CENTER_mm, config.PTV_RADIUS_mm, style.PTV_COLOR, alpha=0.6)
a, b, c = config.HEAD_SEMI_AXES_mm
style.equal_3d_axes(ax, [[-a, -b, -c], [a, b, c]])
ax.view_init(elev=22, azim=-60)
ax.set_xlabel("x (mm)")
ax.set_ylabel("y (mm)")
ax.set_zlabel("z (mm)")
ax.set_title("(a) Entry points, and each beam from there to the isocenter")
ax.legend(loc="upper left", fontsize=7.5)

# (b) The plane x = -30 mm through the isocenter, with the beams that lie in it (longitude 90 or 270 deg).
ax2 = fig.add_subplot(1, 2, 2)
iso = config.ISOCENTER_mm
scale = np.sqrt(1 - ((iso[0] - config.HEAD_CENTER_mm[0]) / a) ** 2)    # the head's cut is an ellipse b*scale by c*scale
angle = np.linspace(0, 2 * np.pi, 300)
ax2.plot(config.HEAD_CENTER_mm[1] + b * scale * np.cos(angle), config.HEAD_CENTER_mm[2] + c * scale * np.sin(angle),
         color=style.ROD_COLOR, linewidth=1.5, label="head (skin)")
ax2.plot(iso[1] + config.PTV_RADIUS_mm * np.cos(angle), iso[2] + config.PTV_RADIUS_mm * np.sin(angle),
         color=style.PTV_COLOR, linewidth=1.5, label="PTV")
in_plane = np.isclose(np.cos(np.radians(longitude_deg)), 0, atol=1e-9)
sources = source_positions(u)
for j in np.flatnonzero(in_plane):
    ax2.plot([sources[j, 1], iso[1]], [sources[j, 2], iso[2]], color=style.RING_COLORS[rings[j]], linewidth=1.2)
    ax2.plot(E[j, 1], E[j, 2], "o", color=style.RING_COLORS[rings[j]], markersize=6)
    label_drop = 0 if E[j, 2] > 15 else (8 if E[j, 2] > 10 else 18)    # keeps the three labels at the front apart
    ax2.annotate(f"beam {beam_ids[j]}", (E[j, 1], E[j, 2]), textcoords="offset points", xytext=(7, 6 - label_drop), fontsize=8)
ax2.plot(*iso[1:], "+", color=style.PTV_COLOR, markersize=10, mew=2, label="isocenter")
ax2.plot([], [], "o", color=style.RING_COLORS["E"], label="entry point")
ax2.set_xlim(-140, 170)
ax2.set_ylim(-90, 140)
ax2.set_aspect("equal")
ax2.set_xlabel("y (mm), anterior to the right")
ax2.set_ylabel("z (mm), superior up")
ax2.set_title(f"(b) The plane $x = {iso[0]:g}$ mm through the isocenter")
ax2.legend(loc="lower right", fontsize=8)
fig.tight_layout()
style.save_figure(fig, "task6_skin_entry")
