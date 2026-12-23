"""
run_task14_forward_planning.py - Task 14: iterative forward planning, demonstrated on a failing plan.
Start: the first plan of a 32 mm beam diameter (every beam that crosses the OAR blocked) with T_rad = 97 min,
which fails PTV coverage and dose fall-off. Each iteration follows the assignment's order:
  step 1  set T_rad to the shortest time that gives the coldest PTV point D100; stop if all goals pass
  step 2  otherwise unblock the next least unsafe blocked beam (Task 7 safety ranking)
Saves outputs/task14_forward_planning.txt, outputs/task14_evolution.png and the three Task 13 figures of the
final plan (outputs/task14_{ptv_coverage,falloff,oar_sparing}.png).

Importing run_task12_design reruns Task 12 first (accepted by the group).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import config
import plot_style as style
from dose import point_dose_all_beams
from dose_tables import rdf_table
from beam_safety import beam_safety, safety_ranking, initial_beam_mask, unblock_least_unsafe
from run_task12_design import sample_sphere_points, sample_sphere_shell, beam_ids, S, E, u, D0, DAF
from dose_figures import ptv_coverage_figure, falloff_figure, oar_sparing_figure, SHELL_LIMIT_Gy, OAR_LIMIT_Gy

DIAMETER_mm = 32.0
START_T_RAD_min = 97.0     # just below what the PTV needs (98.8 min) and above the fall-off limit (95.3 min)
SPACING_mm = 1.0
MAX_ITERATIONS = 80
ptv_c, oar_c = config.PTV_CENTER_mm, config.OAR_CENTER_mm

# A 32 mm beam blocks more beams (Task 7) and has a wider RDF (Task 4)
r_beam = DIAMETER_mm / 2
RDF = rdf_table(beam_radius_mm=r_beam)
h, V = beam_safety(u, r_beam_mm=r_beam)
ranking = safety_ranking(h, V)

# The evaluation points of Task 13: PTV grid, shell 20 mm outside the PTV, OAR grid plus surface
ptv_pts = sample_sphere_points(ptv_c, config.PTV_RADIUS_mm, SPACING_mm)
shell_pts = sample_sphere_shell(ptv_c, config.PTV_RADIUS_mm + 20.0, SPACING_mm)
oar_pts = np.vstack([sample_sphere_points(oar_c, config.OAR_RADIUS_mm, SPACING_mm),
                     sample_sphere_shell(oar_c, config.OAR_RADIUS_mm, SPACING_mm)])


def dose_rate_fn(mask):
    return lambda points: point_dose_all_beams(points, S, E, u, mask, D0, 1.0, DAF, RDF)


def evaluate(mask, T_rad):
    """The three goals for one plan: PTV min, shell max and OAR max dose (Gy)."""
    rate = dose_rate_fn(mask)
    ptv_rate = rate(ptv_pts)
    T = config.D100_Gy / ptv_rate.min() if T_rad is None else T_rad   # None: step 1 sets T_rad
    return {"T_rad": T, "on": int(mask.sum()), "crossing_on": int(np.sum(mask & (V > 0))),
            "ptv_min": T * ptv_rate.min(), "shell_max": T * rate(shell_pts).max(), "oar_max": T * rate(oar_pts).max()}


def passes(p):
    return (p["ptv_min"] >= config.D100_Gy - 1e-9, p["shell_max"] <= SHELL_LIMIT_Gy, p["oar_max"] <= OAR_LIMIT_Gy)


# Iteration 0 is the starting plan; each later iteration has k beams unblocked and T_rad set by step 1
mask = initial_beam_mask(V)
history = [dict(evaluate(mask, START_T_RAD_min), it=0, action=f"start: {DIAMETER_mm:g} mm first plan")]
k = 0
while not all(passes(history[-1])) and k < MAX_ITERATIONS:
    if len(history) > 1:   # step 1 already tried for this mask: step 2, unblock the next least unsafe beam
        k += 1
        mask = unblock_least_unsafe(V, ranking, k)
        j = [b for b in ranking if not initial_beam_mask(V)[b]][k - 1]
        action = f"step 2: unblock {beam_ids[j]} (V = {V[j]:.1f} mm^3) + step 1"
    else:
        action = "step 1: T_rad to the PTV minimum"
    history.append(dict(evaluate(mask, None), it=len(history), action=action))
final = history[-1]
valid = all(passes(final))

# ---- Text log --------------------------------------------------------------------------------
lines = [
    "Task 14: iterative forward planning from a failing plan",
    "",
    f"Beam diameter {DIAMETER_mm:g} mm: {int(np.sum(V > 0))} of {len(V)} beams cross the OAR and start blocked",
    f"Goals: PTV min >= {config.D100_Gy:g} Gy, shell max <= {SHELL_LIMIT_Gy:g} Gy, OAR max <= {OAR_LIMIT_Gy:g} Gy",
    "",
    f"{'it':>3s} {'on':>4s} {'T_rad':>7s} {'PTV min':>8s} {'shell max':>9s} {'OAR max':>8s}  goals  action",
]
for p in history:
    flags = "".join("p" if ok else "F" for ok in passes(p))
    lines.append(f"{p['it']:3d} {p['on']:4d} {p['T_rad']:7.2f} {p['ptv_min']:8.2f} {p['shell_max']:9.2f} "
                 f"{p['oar_max']:8.2f}  {flags:5s}  {p['action']}")
lines += ["", "(goals: p = pass, F = fail, in the order PTV, fall-off, OAR)", "",
          f"Final plan: {'VALID' if valid else 'NOT VALID'} after {final['it']} iterations, {final['on']} beams on "
          f"({final['crossing_on']} of them cross the OAR), T_rad = {final['T_rad']:.2f} min", ""]

# Task 13 figures for the final plan
label = f"final {DIAMETER_mm:g} mm plan"
rate = dose_rate_fn(mask)
lines += ptv_coverage_figure(rate, final["T_rad"], label, "task14_ptv_coverage", SPACING_mm, task="Task 14") + [""]
lines += falloff_figure(rate, final["T_rad"], label, "task14_falloff", SPACING_mm, task="Task 14") + [""]
lines += oar_sparing_figure(rate, final["T_rad"], label, "task14_oar_sparing", SPACING_mm, task="Task 14")

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task14_forward_planning.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- Evolution figure: plan settings (top) and the three goals (bottom) against iteration ------
it = np.array([p["it"] for p in history])
FAIL_COLOR, PASS_COLOR, LINE_COLOR = "#a00000", "black", style.HEAD_COLOR

fig = plt.figure(figsize=(11, 6.6))
grid = fig.add_gridspec(2, 6, hspace=0.45, wspace=1.2)
ax_on, ax_t = fig.add_subplot(grid[0, 0:3]), fig.add_subplot(grid[0, 3:6])
ax_goals = [fig.add_subplot(grid[1, 0:2]), fig.add_subplot(grid[1, 2:4]), fig.add_subplot(grid[1, 4:6])]

on = np.array([p["on"] for p in history])
crossing = np.array([p["crossing_on"] for p in history])
ax_on.bar(it, crossing, color=style.UNSAFE_DARK, width=0.6)
for x, n_cross, n_on in zip(it, crossing, on):
    ax_on.text(x, n_cross + 0.15, f"{n_on} on", ha="center", fontsize=7.5)
ax_on.set_ylim(0, max(crossing.max(), 1) + 1.2)
ax_on.yaxis.set_major_locator(MaxNLocator(integer=True))
ax_on.set_ylabel("Unblocked beams\nthat cross the OAR")
ax_on.set_title(f"(a) Blocking: OAR-crossing beams unblocked (label: all beams on, of {len(V)})", fontsize=9)

ax_t.plot(it, [p["T_rad"] for p in history], color=style.BEAM_COLOR, marker="o", markersize=4)
ax_t.set_ylabel("T_rad (min)")
ax_t.set_title("(b) Irradiation time", fontsize=9)

for ax, key, limit, kind, title in zip(
        ax_goals, ("ptv_min", "shell_max", "oar_max"), (config.D100_Gy, SHELL_LIMIT_Gy, OAR_LIMIT_Gy),
        (">=", "<=", "<="), ("(c) PTV coverage: PTV min", "(d) Dose fall-off: shell max", "(e) OAR sparing: OAR max")):
    y = np.array([p[key] for p in history])
    ok = y >= limit - 1e-9 if kind == ">=" else y <= limit
    ax.plot(it, y, color=LINE_COLOR, linewidth=1, zorder=1)
    ax.scatter(it[ok], y[ok], color=PASS_COLOR, s=18, zorder=2, label="pass")
    ax.scatter(it[~ok], y[~ok], color=FAIL_COLOR, marker="x", s=30, zorder=2, label="fail")
    ax.axhline(limit, color="black", linestyle="--", linewidth=1, label=f"limit {kind} {limit:g} Gy")
    ax.set_ylabel("Dose (Gy)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7.5, loc="best")
ax_goals[2].set_ylim(0, OAR_LIMIT_Gy * 1.15)

for ax in [ax_on, ax_t] + ax_goals:
    ax.set_xlabel("Iteration")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
fig.suptitle(f"Task 14: forward planning from the {DIAMETER_mm:g} mm first plan "
             f"({'valid' if valid else 'not valid'} after {final['it']} iterations)",
             fontsize=10)
style.save_figure(fig, "task14_evolution")
