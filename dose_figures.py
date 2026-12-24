"""
dose_figures.py - Tasks 13 and 14: one figure per treatment constraint, for any plan.
  ptv_coverage_figure  every PTV point gets at least D100 (cut-away 3D point cloud)
  falloff_figure       no point 20 mm outside the PTV surface gets more than 50% of D100
  oar_sparing_figure   no OAR point gets more than 40% of D100
Each takes dose_rate(points) -> Gy/min for the plan, the irradiation time T_rad, a plan label for the title
the output file name and the task named in the title, saves outputs/<name>.png and returns lines of text for the printout.

Importing run_task12_design (for its sphere samplers) reruns Task 12 first (accepted by the group).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, colors
import config
import plot_style as style
from run_task12_design import sample_sphere_points, sample_sphere_shell

FALLOFF_mm = 20.0
SHELL_LIMIT_Gy = 0.5 * config.D100_Gy
OAR_LIMIT_Gy = 0.4 * config.D100_Gy
ptv_c, oar_c = config.PTV_CENTER_mm, config.OAR_CENTER_mm
R_ptv, R_oar = config.PTV_RADIUS_mm, config.OAR_RADIUS_mm

# Camera at a low elevation, at right angles to the PTV -> OAR line, so the gap between them is
# shown at full length (azimuth solves cam . (OAR - PTV) = 0).
ELEV = 15.0
_v = oar_c - ptv_c
_el = np.radians(ELEV)
AZIM = np.degrees(np.arctan2(_v[1], _v[0])
                  + np.arccos(-_v[2] * np.sin(_el) / (np.cos(_el) * np.hypot(_v[0], _v[1]))))
CAM = np.array([np.cos(_el) * np.cos(np.radians(AZIM)), np.cos(_el) * np.sin(np.radians(AZIM)), np.sin(_el)])


def _pass_fail(ok):
    return "PASS" if ok else "FAIL"


def _limit_cmap(limit):
    """Single-hue ramp from 0 to the limit, stopped at a clearly red step so "at the limit" never looks
    like the black used above it."""
    cmap = colors.ListedColormap(cm.Reds(np.linspace(0.12, 0.78, 256)))
    cmap.set_over("black")
    return cmap, colors.Normalize(0, limit)


def _wire_sphere(ax, center, radius, color, linewidth=0.4, alpha=0.5):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 16))
    ax.plot_wireframe(center[0] + radius * np.cos(u) * np.sin(v), center[1] + radius * np.sin(u) * np.sin(v),
                      center[2] + radius * np.cos(v), color=color, linewidth=linewidth, alpha=alpha)


def _ring(ax, point):
    ax.scatter(*point, s=110, facecolors="none", edgecolors="black", linewidths=1.6, depthshade=False)


def _limit_colorbar(fig, ax, cmap, norm, what, limit):
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal",
                      shrink=0.7, pad=0.08, extend="max")
    cb.set_label(f"{what} dose (Gy), scale ends at the {limit:g} Gy limit (black = above it)")


def ptv_coverage_figure(dose_rate, T_rad, plan_label, name, spacing_mm=1.0, task="Task 13"):
    """Cut-away 3D point cloud of the PTV (and the OAR for context), coldest PTV point ringed.
    The coldest PTV point and the hottest OAR point lie on the sphere surfaces, which the 3D grids only
    touch in a few places, so surface points are added to both grids for the extremes."""
    ptv_pts = sample_sphere_points(ptv_c, R_ptv, spacing_mm)
    oar_pts = sample_sphere_points(oar_c, R_oar, spacing_mm)
    ptv_surf = sample_sphere_shell(ptv_c, R_ptv, spacing_mm)
    ptv_dose, oar_dose = T_rad * dose_rate(ptv_pts), T_rad * dose_rate(oar_pts)
    surf_dose = T_rad * dose_rate(ptv_surf)
    oar_max = max(oar_dose.max(), (T_rad * dose_rate(sample_sphere_shell(oar_c, R_oar, spacing_mm))).max())
    all_pts, all_dose = np.vstack([ptv_pts, ptv_surf]), np.concatenate([ptv_dose, surf_dose])
    coldest, ptv_min = all_pts[np.argmin(all_dose)], all_dose.min()
    covered = 100.0 * np.mean(ptv_dose >= config.D100_Gy - 1e-9)       # share of the PTV volume (grid)
    result = _pass_fail(ptv_min >= config.D100_Gy - 1e-9)

    # Keep the far half of each sphere so the cut face looks at the camera and shows the inside
    far_ptv, far_oar = (ptv_pts - ptv_c) @ CAM <= 0, (oar_pts - oar_c) @ CAM <= 0
    dmax = float(np.ceil(ptv_dose.max() / 5) * 5)
    cmap = colors.ListedColormap(cm.Reds(np.linspace(0.12, 1.0, 256)))
    norm = colors.Normalize(0, dmax)

    fig = plt.figure(figsize=(7, 5.6))
    ax = fig.add_subplot(111, projection="3d", proj_type="ortho")
    ax.scatter(*ptv_pts[far_ptv].T, c=ptv_dose[far_ptv], cmap=cmap, norm=norm, s=4, depthshade=False)
    ax.scatter(*oar_pts[far_oar].T, c=oar_dose[far_oar], cmap=cmap, norm=norm, s=4, depthshade=False,
               edgecolors=style.OAR_COLOR, linewidths=0.1)
    _ring(ax, coldest)
    ax.text(*(ptv_c + [0, 0, -R_ptv - 8]), "PTV", fontsize=8)
    ax.text(*(oar_c + [0, 0, R_oar + 4]), f"OAR  max {oar_max:.2f} Gy", fontsize=8)
    ax.text2D(0.02, 0.95, f"{covered:.0f}% of PTV >= {config.D100_Gy:g} Gy: {result}\n"
              f"PTV min {ptv_min:.2f} Gy (ringed), max {ptv_dose.max():.2f} Gy",
              transform=ax.transAxes, fontsize=8.5, va="top")
    style.equal_3d_axes(ax, np.vstack([ptv_c - 32, ptv_c + 32, oar_c - 18, oar_c + 18]))
    ax.view_init(elev=ELEV, azim=AZIM)
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, pad=0.1)
    cb.set_label("Dose (Gy)")
    cb.ax.axhline(config.D100_Gy, color="black", linewidth=1.2)
    ticks = np.arange(0, dmax + 1e-9, 10)
    cb.set_ticks(ticks, labels=[f"{t:g} (D100)" if t == config.D100_Gy else f"{t:g}" for t in ticks])
    ax.set_title(f"{task}: PTV coverage, {plan_label} (cut-away, T_rad = {T_rad:.1f} min)")
    style.save_figure(fig, name)

    return [
        f"PTV coverage ({len(ptv_pts)} grid + {len(ptv_surf)} surface points): min = {ptv_min:.2f} Gy "
        f"(grid alone {ptv_dose.min():.2f} Gy), max = {ptv_dose.max():.2f} Gy, mean = {ptv_dose.mean():.2f} Gy",
        f"  minimum-dose point at {np.round(coldest, 1)} mm ({np.linalg.norm(coldest - ptv_c):.1f} mm from the PTV center)",
        f"  {covered:.1f}% of the PTV volume receives >= {config.D100_Gy:g} Gy; PTV min >= {config.D100_Gy:g} Gy: {result}",
    ]


def falloff_figure(dose_rate, T_rad, plan_label, name, spacing_mm=1.0, task="Task 13"):
    """(a) dose on the shell 20 mm outside the PTV surface, (b) highest dose vs distance from the PTV surface."""
    r_shell = R_ptv + FALLOFF_mm
    shell = sample_sphere_shell(ptv_c, r_shell, spacing_mm)
    d_shell = T_rad * dose_rate(shell)
    k = np.argmax(d_shell)
    hottest = d_shell[k]
    result = _pass_fail(hottest <= SHELL_LIMIT_Gy)
    # Highest dose on spheres around the PTV center, every 1 mm out from the PTV surface
    dist = np.arange(0.0, 35.01, 1.0)
    max_at = np.array([T_rad * dose_rate(sample_sphere_shell(ptv_c, R_ptv + s, 2.0)).max() for s in dist])

    cmap, norm = _limit_cmap(SHELL_LIMIT_Gy)
    fig = plt.figure(figsize=(11, 5.4))
    ax = fig.add_subplot(1, 2, 1, projection="3d", proj_type="ortho")
    ax.scatter(*shell.T, c=d_shell, cmap=cmap, norm=norm, s=3, depthshade=False)
    _wire_sphere(ax, ptv_c, R_ptv, style.PTV_COLOR)
    _wire_sphere(ax, oar_c, R_oar, style.OAR_COLOR)
    _ring(ax, shell[k])
    ax.text2D(0.02, 0.95, f"Max shell dose: {hottest:.2f} Gy (ringed)", transform=ax.transAxes, fontsize=9)
    style.equal_3d_axes(ax, np.vstack([ptv_c - r_shell, ptv_c + r_shell]))
    hot = shell[k] - ptv_c  # look straight at the hottest shell point so it is on the visible side
    ax.view_init(elev=np.degrees(np.arcsin(hot[2] / np.linalg.norm(hot))),
                 azim=np.degrees(np.arctan2(hot[1], hot[0])))
    _limit_colorbar(fig, ax, cmap, norm, "Shell", SHELL_LIMIT_Gy)
    ax.set_title(f"(a) Dose on the shell {FALLOFF_mm:g} mm outside the PTV (r = {r_shell:g} mm)", fontsize=9)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(dist, max_at, color=style.PTV_COLOR, linewidth=2, label="highest dose at this distance")
    ax2.axhline(SHELL_LIMIT_Gy, color="black", linestyle="--", linewidth=1,
                label=f"limit {SHELL_LIMIT_Gy:g} Gy (50%)")
    ax2.axvline(FALLOFF_mm, color="gray", linestyle=":", linewidth=1)
    ax2.axhline(config.D100_Gy, color="gray", linestyle=":", linewidth=0.8)
    ax2.plot([FALLOFF_mm], [hottest], "o", color="black")
    ax2.annotate(f"Max shell dose: {hottest:.2f} Gy ({result})", (FALLOFF_mm, hottest),
                 xytext=(8, 10), textcoords="offset points", fontsize=8.5)
    ax2.text(0.5, config.D100_Gy + 1, f"prescription {config.D100_Gy:g} Gy", fontsize=8, color="gray")
    ax2.set_xlabel("Distance outside the PTV surface (mm)")
    ax2.set_ylabel("Highest dose at that distance (Gy)")
    ax2.set_xlim(0, dist[-1])
    ax2.set_ylim(0, None)
    ax2.legend(loc="upper right")
    ax2.set_title("(b) Dose fall-off outside the PTV", fontsize=9)
    fig.suptitle(f"{task}: dose fall-off constraint ({plan_label}, T_rad = {T_rad:.1f} min)", fontsize=10)
    fig.subplots_adjust(wspace=0.3)
    style.save_figure(fig, name)

    return [
        f"Dose fall-off (shell r = {r_shell:g} mm, {len(shell)} points): max {hottest:.2f} Gy "
        f"at {np.round(shell[k], 1)} mm, limit {SHELL_LIMIT_Gy:g} Gy: {result}",
        "  highest dose vs distance outside the PTV surface (mm : Gy): "
        + ", ".join(f"{s:g}:{m:.1f}" for s, m in zip(dist[::5], max_at[::5])),
    ]


def oar_sparing_figure(dose_rate, T_rad, plan_label, name, spacing_mm=1.0, task="Task 13"):
    """(a) dose on the OAR surface, hottest point ringed, (b) cumulative DVH of the OAR."""
    # Grid points fill the OAR (for the DVH); surface points catch the hottest spot on its edge
    oar_pts = sample_sphere_points(oar_c, R_oar, spacing_mm)
    oar_surf = sample_sphere_shell(oar_c, R_oar, spacing_mm)
    d_oar, d_surf = T_rad * dose_rate(oar_pts), T_rad * dose_rate(oar_surf)
    all_pts, all_d = np.vstack([oar_pts, oar_surf]), np.concatenate([d_oar, d_surf])
    k = np.argmax(all_d)
    hottest = all_d[k]
    result = _pass_fail(hottest <= OAR_LIMIT_Gy)

    cmap, norm = _limit_cmap(OAR_LIMIT_Gy)
    fig = plt.figure(figsize=(11, 5.4))
    ax = fig.add_subplot(1, 2, 1, projection="3d", proj_type="ortho")
    ax.scatter(*oar_surf.T, c=d_surf, cmap=cmap, norm=norm, s=4, depthshade=False)
    _wire_sphere(ax, ptv_c, R_ptv, style.PTV_COLOR, linewidth=0.6, alpha=0.7)
    _ring(ax, all_pts[k])
    ax.text2D(0.02, 0.95, f"Max OAR dose: {hottest:.2f} Gy (ringed)", transform=ax.transAxes, fontsize=9)
    ax.text(*(ptv_c + [0, 0, -R_ptv - 8]), "PTV", fontsize=8, color=style.PTV_COLOR)
    style.equal_3d_axes(ax, np.vstack([ptv_c - R_ptv, ptv_c + R_ptv, oar_c - R_oar, oar_c + R_oar]))
    ax.view_init(elev=ELEV, azim=AZIM)
    _limit_colorbar(fig, ax, cmap, norm, "OAR", OAR_LIMIT_Gy)
    ax.set_title("(a) Dose on the OAR surface", fontsize=9)

    # Cumulative DVH: 200 bins from 0 to past the limit, % of grid points at or above each lower edge
    counts, edges = np.histogram(d_oar, bins=200, range=(0, max(OAR_LIMIT_Gy * 1.25, d_oar.max())))
    pct = 100.0 * np.cumsum(counts[::-1])[::-1] / len(d_oar)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.step(np.append(edges[:-1], edges[-1]), np.append(pct, 0.0), where="post", color=style.OAR_COLOR,
             linewidth=2, label="OAR")
    ax2.axvline(OAR_LIMIT_Gy, color="black", linestyle="--", linewidth=1, label=f"limit {OAR_LIMIT_Gy:g} Gy (40%)")
    ax2.plot([hottest], [0], "o", color="black", clip_on=False, zorder=5)
    ax2.annotate(f"Max OAR dose: {hottest:.2f} Gy ({result})", (hottest, 0),
                 xytext=(0, 30), textcoords="offset points", ha="center", fontsize=8.5)
    ax2.set_xlabel("Dose (Gy)")
    ax2.set_ylabel("OAR volume receiving at least this dose (%)")
    ax2.set_xlim(0, edges[-1])
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper right")
    ax2.set_title("(b) Dose-volume histogram of the OAR", fontsize=9)
    fig.suptitle(f"{task}: OAR sparing constraint ({plan_label}, T_rad = {T_rad:.1f} min)", fontsize=10)
    fig.subplots_adjust(wspace=0.3)
    style.save_figure(fig, name)

    return [
        f"OAR sparing ({len(oar_pts)} grid + {len(oar_surf)} surface points): max {hottest:.2f} Gy "
        f"at {np.round(all_pts[k], 1)} mm ({np.linalg.norm(all_pts[k] - ptv_c) - R_ptv:.1f} mm from the PTV surface), "
        f"limit {OAR_LIMIT_Gy:g} Gy: {result}",
        f"  OAR grid: mean = {d_oar.mean():.2f} Gy, {100 * np.mean(d_oar >= 1.0):.1f}% of the volume >= 1 Gy",
    ]
