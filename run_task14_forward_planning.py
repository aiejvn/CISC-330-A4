"""
run_task14_forward_planning.py - Task 14: iterative forward planning (planning.py) from a failing plan.
Baseline: the 34 mm first plan (every beam that crosses the OAR blocked) with T_rad = 95 min, which fails PTV
coverage and dose fall-off. Steps 1 (time) and 2 (blocking) stall, so the costly steps 3 to 5 are tried in order;
step 5 (beam diameter) restarts the cycle of steps 1 and 2 at 32 mm, which gives a valid plan.
Our actual plan is the 30 mm first plan of Task 13, which passes at step 1.
Saves outputs/task14_forward_planning.txt, outputs/task14_evolution.png and the three Task 13 figures of the
final plan (outputs/task14_{ptv_coverage,falloff,oar_sparing}.png).

The evaluation points come from Task 12 (sample_sphere_points, sample_sphere_shell) and the doses from Tasks 2
to 11; importing run_task12_design reruns Task 12 first (accepted by the group).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import config
import plot_style as style
import planning as pl
from run_task12_design import sample_sphere_points, sample_sphere_shell
from dose_figures import ptv_coverage_figure, falloff_figure, oar_sparing_figure

SPACING_mm = 1.0
BASELINE = (34.0, 95.0)  # diameter (mm), starting T_rad (min): below the PTV minimum (100.5), above the fall-off bound (90.1)
ptv_c, oar_c = config.PTV_CENTER_mm, config.OAR_CENTER_mm

# PTV and OAR: 3D grid plus surface points (their extreme points lie on the surface); shell: surface points
goals = pl.Goals(np.vstack([sample_sphere_points(ptv_c, config.PTV_RADIUS_mm, SPACING_mm),
                            sample_sphere_shell(ptv_c, config.PTV_RADIUS_mm, SPACING_mm)]),
                 sample_sphere_shell(ptv_c, config.PTV_RADIUS_mm + 20.0, SPACING_mm),
                 np.vstack([sample_sphere_points(oar_c, config.OAR_RADIUS_mm, SPACING_mm),
                            sample_sphere_shell(oar_c, config.OAR_RADIUS_mm, SPACING_mm)]))


def flags(p):
    return "".join("p" if ok else "F" for ok in pl.passes(p))


def describe(shots, T_rad):
    return [f"  shot {i + 1}: isocenter {np.round(s['isocenter'], 2)} mm, {s['diameter']:g} mm beams, "
            f"{int(s['mask'].sum())} beams on, T = {s['share'] * T_rad:.2f} min" for i, s in enumerate(shots)]


start = pl.make_shot(ptv_c, BASELINE[0])
shots, final, valid, history, escalation = pl.forward_plan(goals, start, BASELINE[1])

lines = ["Task 14: iterative forward planning from a failing plan",
         f"Goals: PTV min >= {config.D100_Gy:g} Gy, shell max <= {pl.SHELL_LIMIT_Gy:g} Gy, "
         f"OAR max <= {pl.OAR_LIMIT_Gy:g} Gy (goals column: p = pass, F = fail, in that order)",
         f"Baseline: {BASELINE[0]:g} mm first plan, {int(np.sum(~start['mask']))} beams blocked, "
         f"T_rad = {BASELINE[1]:g} min", "",
         f"{'it':>3s} {'step':>4s} {'on':>4s} {'T_rad':>7s} {'PTV min':>8s} {'shell max':>9s} {'OAR max':>8s}  goals  action"]
lines += [f"{p['it']:3d} {p['step']:4d} {p['on']:4d} {p['T_rad']:7.2f} {p['ptv_min']:8.2f} {p['shell_max']:9.2f} "
          f"{p['oar_max']:8.2f}  {flags(p):5s}  {p['action']}" for p in history]
lines += ["", "Costly steps tried: " + ", ".join(f"step {e['step']} {'valid' if e['valid'] else 'not valid'}"
                                                 for e in escalation)]
blocked = [pl.beam_ids[j] for j in np.nonzero(~shots[0]["mask"])[0]]
unblocked = [pl.beam_ids[j] for j in np.nonzero(shots[0]["mask"] &
                                                 (pl.geometry(shots[0]["isocenter"], shots[0]["diameter"])["V"] > 0))[0]]
lines += [f"Final plan: {'VALID' if valid else 'NOT VALID'} after {history[-1]['it']} iterations, "
          f"T_rad = {final['T_rad']:.2f} min (total)"] + describe(shots, final["T_rad"])
lines += [f"  OAR-crossing beams unblocked ({len(unblocked)}): {', '.join(unblocked)}",
          f"  beams blocked ({len(blocked)}): {', '.join(blocked)}", ""]

label = f"final {shots[0]['diameter']:g} mm plan"
rate = pl.plan_rate_fn(shots)
lines += ptv_coverage_figure(rate, final["T_rad"], label, "task14_ptv_coverage", SPACING_mm, task="Task 14") + [""]
lines += falloff_figure(rate, final["T_rad"], label, "task14_falloff", SPACING_mm, task="Task 14") + [""]
lines += oar_sparing_figure(rate, final["T_rad"], label, "task14_oar_sparing", SPACING_mm, task="Task 14")

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task14_forward_planning.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))


# ---- Evolution figure: plan settings (top) and the three goals (bottom) against iteration ------
STEP_SHADES = {3: "#eaf2f2", 4: "#dbe9e9", 5: "#cce0e0"}
STEP_NAMES = {3: "step 3: fractions", 4: "step 4: isocenters", 5: "step 5: diameter, steps 1-2 again"}

it = np.array([p["it"] for p in history])
fig = plt.figure(figsize=(11, 6.8))
grid = fig.add_gridspec(2, 6, hspace=0.45, wspace=1.2)
ax_on, ax_t = fig.add_subplot(grid[0, 0:3]), fig.add_subplot(grid[0, 3:6])
ax_goals = [fig.add_subplot(grid[1, 0:2]), fig.add_subplot(grid[1, 2:4]), fig.add_subplot(grid[1, 4:6])]

on = np.array([p["on"] for p in history])
crossing = np.array([p["crossing_on"] for p in history])
ax_on.bar(it, crossing, color=style.UNSAFE_DARK, width=0.6)
shown = None
for i, (x, n_cross, n_on, p) in enumerate(zip(it, crossing, on, history)):
    # label the first and last iteration of each step and every iteration with two shots, skipping repeats
    first = i == 0 or history[i - 1]["step"] != p["step"]
    last = i + 1 == len(history) or history[i + 1]["step"] != p["step"]
    if (first or last or p["shots"] > 1) and n_on != shown:
        ax_on.text(x, n_cross + 0.15, f"{n_on}" + (f"\n({p['shots']} shots)" if p["shots"] > 1 else ""),
                   ha="center", fontsize=7)
        shown = n_on
ax_on.set_ylim(0, max(crossing.max(), 1) * 1.25 + 1.5)
ax_on.yaxis.set_major_locator(MaxNLocator(integer=True))
ax_on.set_ylabel("Beams on that\ncross the OAR")
ax_on.set_title("(a) Blocking: OAR-crossing beams on (label: all beams on)", fontsize=9)

ax_t.plot(it, [p["T_rad"] for p in history], color=style.BEAM_COLOR, marker="o", markersize=4)
ax_t.set_ylabel("T_rad (min)")
ax_t.set_title("(b) Irradiation time (total of all shots)", fontsize=9)

for ax, key, limit, kind, sub in zip(
        ax_goals, ("ptv_min", "shell_max", "oar_max"), (config.D100_Gy, pl.SHELL_LIMIT_Gy, pl.OAR_LIMIT_Gy),
        (">=", "<=", "<="),
        ("(c) PTV coverage: PTV min", "(d) Dose fall-off: shell max", "(e) OAR sparing: OAR max")):
    y = np.array([p[key] for p in history])
    ok = y >= limit - 1e-9 if kind == ">=" else y <= limit
    ax.plot(it, y, color=style.HEAD_COLOR, linewidth=1, zorder=1)
    ax.scatter(it[ok], y[ok], color="black", s=14, zorder=2)
    ax.scatter(it[~ok], y[~ok], color="#a00000", marker="x", s=24, zorder=2)
    ax.axhline(limit, color="black", linestyle="--", linewidth=1)
    ax.set_ylabel("Dose (Gy)")
    ax.set_title(f"{sub} {kind} {limit:g} Gy", fontsize=9)

for ax in [ax_on, ax_t] + ax_goals:
    for p in history:                          # shade the iterations of the costly steps
        if p["step"] in STEP_SHADES:
            ax.axvspan(p["it"] - 0.5, p["it"] + 0.5, color=STEP_SHADES[p["step"]], zorder=0)
    ax.set_xlabel("Iteration")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
handles = [Line2D([], [], color="black", marker="o", linestyle="none", markersize=4, label="goal passes"),
           Line2D([], [], color="#a00000", marker="x", linestyle="none", markersize=5, label="goal fails"),
           Line2D([], [], color="black", linestyle="--", linewidth=1, label="limit")]
handles += [Patch(color=STEP_SHADES[s], label=STEP_NAMES[s]) for s in (3, 4, 5)]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, bbox_to_anchor=(0.5, -0.01))
fig.suptitle(f"Task 14: forward planning from the {BASELINE[0]:g} mm first plan "
             f"({'valid' if valid else 'not valid'} after {history[-1]['it']} iterations)", fontsize=10)
style.save_figure(fig, "task14_evolution")
