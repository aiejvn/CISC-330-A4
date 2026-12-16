"""
run_task1_transform.py - Task 1: F_MRI<-GK from the assignment's fiducials, its rotation and
translation, and how well the fiducials fit the fiducial box.
Saves outputs/task1_transform.txt and outputs/task1_fiducial_box.png.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import config
import plot_style as style
from registration import diagonal_point_gk, gk_to_mri_transform, distances_from_rods
from geometry import invert_rigid, apply_transform, rotation_angle_axis

fiducials = config.FIDUCIALS_MRI_mm
F_mri_from_gk = gk_to_mri_transform(fiducials)
F_gk_from_mri = invert_rigid(F_mri_from_gk)
angle_deg, axis = rotation_angle_axis(F_mri_from_gk)
distances = distances_from_rods(F_mri_from_gk, fiducials)

lines = ["Task 1: Gamma Knife to MRI transform F_MRI<-GK", ""]
lines.append("Point P2 on each diagonal rod (lengths in mm)")
for key, localizer in config.N_LOCALIZERS.items():
    P1, P2, P3 = (fiducials[name] for name in localizer["fiducials"])
    P2_gk, d12, d23, t2 = diagonal_point_gk(P1, P2, P3, localizer["start_mm"], localizer["end_mm"])
    lines.append(f"  {key}: P1, P2, P3 = {', '.join(localizer['fiducials'])}   d12 = {d12:.2f}   d23 = {d23:.2f}"
                 f"   t2 = {t2:.2f}   P2 in F_MRI = {np.round(P2, 2).tolist()}   P2 in F_GK = {np.round(P2_gk, 2).tolist()}")
lines += ["", "F_MRI<-GK"]
lines += ["  " + "  ".join(f"{value:9.5f}" for value in row) for row in np.round(F_mri_from_gk, 5) + 0.0]
lines += ["", f"Rotation: {angle_deg:.3f} deg about the axis {np.round(axis, 4).tolist()}",
          f"Translation: {(np.round(F_mri_from_gk[:3, 3], 4) + 0.0).tolist()} mm", "",
          "Marker-to-model agreement: each fiducial mapped back to F_GK, distance from its rod (mm)"]
lines += [f"  {name}: {distance:.4f}" for name, distance in distances.items()]

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task1_transform.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- Figure: (a) the fiducial box with the MRI slice, in F_GK, (b) the right localizer from the side
fig = plt.figure(figsize=(10, 4.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
rod_ends = []
for key, localizer in config.N_LOCALIZERS.items():
    start, end = np.asarray(localizer["start_mm"]), np.asarray(localizer["end_mm"])
    top_of_end_rod = [end[0], end[1], start[2]]
    bottom_of_start_rod = [start[0], start[1], end[2]]
    n_shape = np.array([bottom_of_start_rod, start, end, top_of_end_rod])   # vertical, diagonal, vertical
    ax.plot(*n_shape.T, color=style.ROD_COLOR, linewidth=2)
    ax.text(*(start + [0, 0, 12]), key, color="black")
    rod_ends += list(n_shape)
corners_mri = np.array([[-110, -80, 0], [110, -80, 0], [110, 130, 0], [-110, 130, 0], [-110, -80, 0]])
corners_gk = apply_transform(F_gk_from_mri, corners_mri)
ax.plot_trisurf(corners_gk[:4, 0], corners_gk[:4, 1], corners_gk[:4, 2], color=style.SLICE_COLOR, alpha=0.35)
ax.plot(*corners_gk.T, color=style.SLICE_COLOR, linewidth=1)
dots_gk = apply_transform(F_gk_from_mri, np.array(list(fiducials.values())))
ax.scatter(*dots_gk.T, color=style.FIDUCIAL_COLOR, s=18, depthshade=False, label="fiducials mapped to $F_{GK}$")
style.equal_3d_axes(ax, np.vstack([rod_ends, corners_gk]))
ax.set_xlabel("$x_{GK}$ (mm)")
ax.set_ylabel("$y_{GK}$ (mm)")
ax.set_zlabel("$z_{GK}$ (mm)")
ax.view_init(elev=18, azim=-60)
ax.set_title("(a) Fiducial box and the MRI slice (gold), in $F_{GK}$")
ax.legend(loc="upper left")

ax2 = fig.add_subplot(1, 2, 2)
right = config.N_LOCALIZERS["R"]
start, end = np.asarray(right["start_mm"]), np.asarray(right["end_mm"])
ax2.plot([start[1], start[1], end[1], end[1]], [end[2], start[2], end[2], start[2]],
         color=style.ROD_COLOR, linewidth=3, label="right localizer rods")
y_line = np.linspace(-90, 90, 2)
slice_line_gk = apply_transform(F_gk_from_mri, np.column_stack([np.full(2, 95.0), y_line, np.zeros(2)]))
ax2.plot(slice_line_gk[:, 1], slice_line_gk[:, 2], color=style.SLICE_COLOR, linewidth=2, label="MRI slice")
for name in right["fiducials"]:
    dot = apply_transform(F_gk_from_mri, fiducials[name])
    ax2.plot(dot[1], dot[2], "o", color=style.FIDUCIAL_COLOR)
    ax2.annotate(name, (dot[1], dot[2]), xytext=(6, 6), textcoords="offset points")
ax2.set_aspect("equal")
ax2.set_xlabel("$y_{GK}$ (mm), anterior to the right")
ax2.set_ylabel("$z_{GK}$ (mm), superior up")
ax2.set_title("(b) Right localizer seen from the patient's right")
ax2.legend(loc="lower center")
fig.tight_layout()
style.save_figure(fig, "task1_fiducial_box")
