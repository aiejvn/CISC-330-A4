"""
design the 3D dose computation domain and test
numerical convergence and runtime across coarse, medium, and fine spacing.

"""
import os
import time
import numpy as np
import config
from dose_tables import effective_dose_rate, daf_table, rdf_table
from beams import load_beams, beam_directions, source_positions, skin_entry_points
from beam_safety import beam_safety, initial_beam_mask
from dose import point_dose_all_beams
import matplotlib.pyplot as plt
import plot_style as style


def sample_sphere_points(center, radius, spacing_mm):
    """Regular 3D grid of points inside a sphere of given center and radius."""
    center = np.asarray(center, dtype=float)
    coords = np.arange(-radius, radius + 1e-9, spacing_mm)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    grid = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    inside = np.linalg.norm(grid, axis=1) <= radius + 1e-9
    return center + grid[inside]


def sample_sphere_shell(center, radius, spacing_mm):
    """
    Approximately uniform points on the surface of a sphere (Fibonacci sphere)
    with approximate spacing `spacing_mm`.
    """
    center = np.asarray(center, dtype=float)
    area = 4.0 * np.pi * radius ** 2
    n_pts = max(100, int(np.ceil(area / (spacing_mm ** 2))))
    indices = np.arange(n_pts, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n_pts)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * indices
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    return center + np.column_stack([x, y, z])


# Precompute geometry and dose tables once (reused across all resolutions)
D0 = effective_dose_rate(config.D0_NOM_Gy_per_min, config.SERVICE_TIME_years, config.CO60_HALF_LIFE_years)
DAF, RDF = daf_table(), rdf_table()
beam_ids, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
S = source_positions(u)
E, _ = skin_entry_points(S, u)
h, V = beam_safety(u)
mask_init = initial_beam_mask(V)

falloff_radius = config.PTV_RADIUS_mm + 20.0  # 35 mm from PTV center
spacings = [4.0, 2.0, 1.0]                    # coarse, medium, fine (mm)

lines = [
    "Task 12: 3D dose computation design and convergence test",
    f"Initial plan: {int(np.sum(mask_init))} active beams, {int(np.sum(~mask_init))} blocked",
    f"Evaluation regions: PTV sphere (r={config.PTV_RADIUS_mm:g} mm), "
    f"OAR sphere (r={config.OAR_RADIUS_mm:g} mm), "
    f"20 mm fall-off shell (r={falloff_radius:g} mm)",
    "",
    f"{'Spacing':>8s} | {'N_PTV':>6s} | {'N_OAR':>6s} | {'N_Shell':>7s} | "
    f"{'Time(s)':>7s} | {'T_rad*':>8s} | {'OAR max*':>8s} | {'Shell max*':>10s}",
    "-" * 80,
]

for sp in spacings:
    t0 = time.perf_counter()
    # grid plus surface points: the coldest PTV point and the hottest OAR point lie on the surfaces
    ptv_pts = np.vstack([sample_sphere_points(config.PTV_CENTER_mm, config.PTV_RADIUS_mm, sp),
                         sample_sphere_shell(config.PTV_CENTER_mm, config.PTV_RADIUS_mm, sp)])
    oar_pts = np.vstack([sample_sphere_points(config.OAR_CENTER_mm, config.OAR_RADIUS_mm, sp),
                         sample_sphere_shell(config.OAR_CENTER_mm, config.OAR_RADIUS_mm, sp)])
    shell_pts = sample_sphere_shell(config.PTV_CENTER_mm, falloff_radius, sp)

    # Dose rates (Gy/min) using T_rad = 1.0 min
    ptv_rate = point_dose_all_beams(ptv_pts, S, E, u, mask_init, D0, 1.0, DAF, RDF)
    oar_rate = point_dose_all_beams(oar_pts, S, E, u, mask_init, D0, 1.0, DAF, RDF)
    shell_rate = point_dose_all_beams(shell_pts, S, E, u, mask_init, D0, 1.0, DAF, RDF)
    elapsed = time.perf_counter() - t0

    # Scale so PTV min hits 40 Gy for direct comparison of dose metrics
    T_scale = config.D100_Gy / np.min(ptv_rate)
    oar_max = float(np.max(oar_rate) * T_scale)
    shell_max = float(np.max(shell_rate) * T_scale)

    lines.append(
        f"{sp:5.1f} mm | {len(ptv_pts):6d} | {len(oar_pts):6d} | {len(shell_pts):7d} | "
        f"{elapsed:7.3f} | {T_scale:8.2f} | {oar_max:8.2f} | {shell_max:10.2f}"
    )

lines += [
    "",
    "*T_rad (min) gives the coldest PTV point 40 Gy, and the OAR and shell maxima (Gy) are for that T_rad.",
    "4 mm for debugging, 1 mm for planning and reporting in Tasks 13 and 14.",
]

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task12_design.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

ptv_plot = sample_sphere_points(config.PTV_CENTER_mm, config.PTV_RADIUS_mm, 3.0)
oar_plot = sample_sphere_points(config.OAR_CENTER_mm, config.OAR_RADIUS_mm, 3.0)
shell_plot = sample_sphere_shell(config.PTV_CENTER_mm, falloff_radius, 6.0)


fig = plt.figure(figsize=(6.8, 5.4))
ax = fig.add_subplot(111, projection="3d")


u_ang = np.linspace(0, 2 * np.pi, 32)
v_ang = np.linspace(0, np.pi, 18)
a, b, c = config.HEAD_SEMI_AXES_mm
hx = config.HEAD_CENTER_mm[0] + a * np.outer(np.cos(u_ang), np.sin(v_ang))
hy = config.HEAD_CENTER_mm[1] + b * np.outer(np.sin(u_ang), np.sin(v_ang))
hz = config.HEAD_CENTER_mm[2] + c * np.outer(np.ones_like(u_ang), np.cos(v_ang))
ax.plot_wireframe(hx, hy, hz, color=style.HEAD_COLOR, alpha=0.45, linewidth=0.5, label="Head ellipsoid")


ax.scatter(*shell_plot.T, s=8, alpha=0.45, color=style.BEAM_COLOR, label="20 mm fall-off shell (r=35 mm)")
ax.scatter(*oar_plot.T, s=10, alpha=0.55, color=style.OAR_COLOR, label="OAR (r=15 mm)")
ax.scatter(*ptv_plot.T, s=12, alpha=0.75, color=style.PTV_COLOR, label="PTV (r=15 mm)")

ax.set_xlabel("x (mm)")
ax.set_ylabel("y (mm)")
ax.set_zlabel("z (mm)")
ax.set_title("Task 12: 3D Dose Evaluation Domain")
ax.legend(loc="upper left", fontsize=8)

style.equal_3d_axes(ax, np.vstack([shell_plot, oar_plot, [[-a, -b, -c], [a, b, c]]]))
style.save_figure(fig, "task12_domain")