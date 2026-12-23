"""
run_task7_beam_safety.py - Task 7: the beam-OAR intersection volume of all 201 beams, their safety
ranking, and the sketch of the method drawn as plots.
Saves outputs/task7_beam_safety.txt and outputs/task7_beam_safety.png.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import config
import plot_style as style
from beams import load_beams, beam_directions
from beam_safety import intersection_volume, beam_safety, safety_ranking, initial_beam_mask

beam_ids, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
h, V = beam_safety(u)
ranking = safety_ranking(h, V)
mask = initial_beam_mask(V)
r_b, R = config.BEAM_RADIUS_mm, config.OAR_RADIUS_mm

lines = ["Task 7: beam safety, from the safest to the least safe beam",
         f"Beam radius r_b = {r_b:g} mm, OAR radius R = {R:g} mm. A beam crosses the OAR when h < r_b + R = {r_b + R:g} mm.",
         f"{np.sum(V == 0)} beams miss the OAR and are on in the first plan, {np.sum(V > 0)} cross it and are blocked.",
         "",
         "Beams blocked in the first plan for other beam diameters (r_b = diameter / 2, blocked when V > 0):"]
for diameter in range(20, 42, 2):
    V_diameter = beam_safety(u, r_beam_mm=diameter / 2)[1]
    lines.append(f"  {diameter:2d} mm beam: {np.sum(~initial_beam_mask(V_diameter)):3d} blocked")
lines += ["", "rank  beam  polar (deg)  longitude (deg)   h (mm)   V (mm^3)   first plan"]
lines += [f"{rank + 1:4d}  {beam_ids[j]:>4s}  {polar_deg[j]:10.1f}  {longitude_deg[j]:14.2f}  {h[j]:7.2f}  {V[j]:9.1f}   "
          f"{'on' if mask[j] else 'blocked'}" for rank, j in enumerate(ranking)]
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task7_beam_safety.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines[:3]))

# The example beam for panels (a) and (b): the blocked beam whose h is closest to 20 mm.
example = np.argmin(np.where(V > 0, np.abs(h - 20.0), np.inf))
along_oar = (config.OAR_CENTER_mm - config.ISOCENTER_mm) @ u[example]   # OAR center along the beam, from the isocenter
h_ex = h[example]

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# (a) The plane that holds the beam's central line and the OAR center.
ax = axes[0, 0]
s = np.linspace(-60, 60, 600)
ax.fill_between(s, -r_b, r_b, color=style.BEAM_COLOR, alpha=0.15, label=f"beam, radius $r_b$ = {r_b:g} mm")
ax.axhline(0, color=style.BEAM_COLOR, linewidth=1, label="beam central line")
half_chord = np.sqrt(np.clip(R ** 2 - (s - along_oar) ** 2, 0, None))
inside = np.abs(s - along_oar) < R
ax.fill_between(s, np.maximum(h_ex - half_chord, -r_b), np.minimum(h_ex + half_chord, r_b),
                where=inside & (h_ex - half_chord < r_b), color=style.OAR_COLOR, alpha=0.5, label="OAR inside the beam")
angle = np.linspace(0, 2 * np.pi, 200)
ax.plot(along_oar + R * np.cos(angle), h_ex + R * np.sin(angle), color=style.OAR_COLOR, label="OAR")
ax.plot(config.PTV_RADIUS_mm * np.cos(angle), config.PTV_RADIUS_mm * np.sin(angle), color=style.PTV_COLOR, label="PTV")
ax.annotate("", xy=(along_oar, h_ex), xytext=(along_oar, 0), arrowprops=dict(arrowstyle="<->", color="black"))
ax.text(along_oar + 1.5, h_ex / 2, "$h$", fontsize=10)
ax.set_aspect("equal")
ax.set_xlabel("along the beam, from the isocenter (mm), beam travels to the right")
ax.set_ylabel("across the beam (mm)")
ax.set_title(f"(a) Beam {beam_ids[example]} and the OAR, side view")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=7.5)

# (b) Beam's eye view of the same beam: the overlap of the two discs, each point weighted by its chord.
ax = axes[0, 1]
x, y = np.meshgrid(np.linspace(-r_b - 2, h_ex + R + 2, 500), np.linspace(-R - 2, R + 2, 400))
rho_squared = (x - h_ex) ** 2 + y ** 2
chord = np.where((rho_squared < R ** 2) & (x ** 2 + y ** 2 < r_b ** 2), 2 * np.sqrt(np.clip(R ** 2 - rho_squared, 0, None)), np.nan)
shade = ax.pcolormesh(x, y, chord, cmap=LinearSegmentedColormap.from_list("oar", ["#d9d2d9", style.OAR_COLOR]), shading="auto")
ax.plot(r_b * np.cos(angle), r_b * np.sin(angle), color=style.BEAM_COLOR, label="beam")
ax.plot(h_ex + R * np.cos(angle), R * np.sin(angle), color=style.OAR_COLOR, label="OAR")
ax.annotate("", xy=(h_ex, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="<->", color="black"))
ax.text(h_ex / 2, 1, "$h$", ha="center", fontsize=10)
fig.colorbar(shade, ax=ax, label=r"length of OAR crossed, $2\sqrt{R^2-\rho^2}$ (mm)")
ax.set_aspect("equal")
ax.set_xlabel("mm")
ax.set_ylabel("mm")
ax.set_title(f"(b) Looking down beam {beam_ids[example]}: $V$ = {V[example]:.0f} mm$^3$")
ax.legend(loc="lower left", fontsize=7.5)

# (c) V depends only on h: the curve, and the 201 beams on it.
ax = axes[1, 0]
h_curve = np.linspace(0, r_b + R + 5, 120)
ax.plot(h_curve, [intersection_volume(value, r_b, R) for value in h_curve], color=style.ROD_COLOR, label="$V(h)$")
ax.plot(h[V == 0], V[V == 0], "o", color=style.SAFE_COLOR, markersize=4, label=f"beams that miss the OAR ({np.sum(V == 0)})")
ax.plot(h[V > 0], V[V > 0], "o", color=style.UNSAFE_DARK, markersize=4, label=f"beams that cross the OAR ({np.sum(V > 0)})")
ax.axvline(r_b + R, color=style.ROD_COLOR, linestyle=":", linewidth=1)
ax.text(r_b + R + 0.5, ax.get_ylim()[1] * 0.45, "$h = r_b + R$", fontsize=9)
ax.set_xlabel("$h$, distance of the OAR center from the beam's central line (mm)")
ax.set_ylabel("intersection volume $V$ (mm$^3$)")
ax.set_title("(c) Intersection volume of each beam")
ax.legend(loc="upper right", fontsize=7.5)

# (d) Where the beams come from: longitude around, polar angle outward, colored by V.
ax = fig.add_subplot(2, 2, 4, projection="polar")
axes[1, 1].remove()
phi = np.radians(longitude_deg)
ax.scatter(phi[V == 0], polar_deg[V == 0], color=style.SAFE_COLOR, s=14, label="misses the OAR")
dots = ax.scatter(phi[V > 0], polar_deg[V > 0], c=V[V > 0], s=16, label="crosses the OAR",
                  cmap=LinearSegmentedColormap.from_list("unsafe", [style.UNSAFE_LIGHT, style.UNSAFE_DARK]))
to_oar = config.OAR_CENTER_mm - config.ISOCENTER_mm
ax.plot(np.arctan2(to_oar[1], to_oar[0]), np.degrees(np.arccos(to_oar[2] / np.linalg.norm(to_oar))), "*",
        color=style.OAR_COLOR, markersize=14, label="direction of the OAR from the isocenter")
ax.set_rlim(40, 90)
ax.set_rticks([54, 61.5, 69, 76.5, 84])
ax.set_yticklabels(["E 54°", "D 61.5°", "C 69°", "B 76.5°", "A 84°"])
ax.set_rlabel_position(250)
ax.tick_params(labelsize=7)
for ring_label in ax.get_yticklabels():
    ring_label.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
fig.colorbar(dots, ax=ax, pad=0.12, label="$V$ (mm$^3$)")
ax.set_title("(d) Source directions: longitude around, polar angle outward", pad=14)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7.5)
fig.tight_layout()
style.save_figure(fig, "task7_beam_safety")
