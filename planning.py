"""
planning.py - Task 14: iterative forward planning with the five measures of the assignment, cheapest first.
  step 1  irradiation time: scale every shot's time so that the coldest PTV point gets D100
  step 2  blocking: block the most OAR-crossing beam while the OAR fails, otherwise unblock the next least
          unsafe beam (Task 7 ranking) that keeps the OAR goal; a rejected or blocked beam is never tried again
  step 3  multiple fractions: a second shot at the same isocenter that also blocks the beams aimed at the
          hottest shell and OAR points, with the time split between the two shots
  step 4  multiple isocenters: a second shot whose isocenter is moved away from the OAR, time split
  step 5  beam diameter: the first plan of a diameter 2 mm, then 4 mm, ... away, repaired by steps 1 and 2
A plan is a list of shots; a shot is an isocenter, a beam diameter, a beam mask and its share of the time.
The dose at a point is the sum over the shots of (shot time) x (shot dose rate).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import config
from dose import point_dose_all_beams
from dose_tables import effective_dose_rate, daf_table, rdf_table
from beams import load_beams, beam_directions, source_positions, skin_entry_points
from beam_safety import beam_safety, safety_ranking, initial_beam_mask
from geometry import distance_point_from_line

SHELL_LIMIT_Gy = 0.5 * config.D100_Gy
OAR_LIMIT_Gy = 0.4 * config.D100_Gy
STALL_ITERATIONS = 10            # step 2 gives up after this many iterations without getting closer to valid
SPLITS = np.round(np.arange(0.05, 1.0, 0.05), 2)   # time shares tried for the first shot in steps 3 and 4
ISOCENTER_SHIFTS_mm = (2.0, 4.0, 6.0)
DIAMETER_STEPS_mm = (2.0, 4.0, 6.0)

D0 = effective_dose_rate(config.D0_NOM_Gy_per_min, config.SERVICE_TIME_years, config.CO60_HALF_LIFE_years)
DAF = daf_table()
beam_ids, _polar, _longitude = load_beams()
u = beam_directions(_polar, _longitude)
_geometry = {}


def geometry(isocenter, diameter_mm):
    """Sources, skin entry points, OAR crossing, safety ranking and RDF of the 201 beams of one shot."""
    key = (tuple(np.round(isocenter, 6)), float(diameter_mm))
    if key not in _geometry:
        S = source_positions(u, isocenter)
        E, _ = skin_entry_points(S, u)
        h, V = beam_safety(u, r_beam_mm=diameter_mm / 2, isocenter=isocenter)
        _geometry[key] = {"S": S, "E": E, "V": V, "ranking": safety_ranking(h, V),
                          "RDF": rdf_table(beam_radius_mm=diameter_mm / 2)}
    return _geometry[key]


def make_shot(isocenter, diameter_mm, mask=None, share=1.0):
    g = geometry(isocenter, diameter_mm)
    return {"isocenter": np.asarray(isocenter, dtype=float), "diameter": float(diameter_mm),
            "mask": initial_beam_mask(g["V"]) if mask is None else mask.copy(), "share": share}


def shot_rate(shot, points):
    """Dose rate (Gy/min) of one shot at the points."""
    g = geometry(shot["isocenter"], shot["diameter"])
    return point_dose_all_beams(points, g["S"], g["E"], u, shot["mask"], D0, 1.0, DAF, g["RDF"])


def plan_rate_fn(shots):
    """Dose per minute of total time for the whole plan (each shot weighted by its share)."""
    return lambda points: sum(s["share"] * shot_rate(s, points) for s in shots)


class Goals:
    """The evaluation points of Task 13 and the check of the three goals for any plan."""

    def __init__(self, ptv_pts, shell_pts, oar_pts):
        self.points = (ptv_pts, shell_pts, oar_pts)
        self.shell_pts, self.oar_pts = shell_pts, oar_pts

    def rates(self, shot):
        return [shot_rate(shot, pts) for pts in self.points]

    def evaluate(self, shots, T_rad=None, rates=None):
        """PTV min, shell max and OAR max (Gy). T_rad=None: step 1, the shortest time covering the PTV."""
        rates = rates or [self.rates(s) for s in shots]
        ptv, shell, oar = [sum(s["share"] * r[i] for s, r in zip(shots, rates)) for i in range(3)]
        T = config.D100_Gy / ptv.min() if T_rad is None else T_rad
        return {"T_rad": T, "ptv_min": T * ptv.min(), "shell_max": T * shell.max(), "oar_max": T * oar.max(),
                "hot_shell": self.shell_pts[np.argmax(shell)], "hot_oar": self.oar_pts[np.argmax(oar)]}


def passes(p):
    return (p["ptv_min"] >= config.D100_Gy - 1e-9, p["shell_max"] <= SHELL_LIMIT_Gy, p["oar_max"] <= OAR_LIMIT_Gy)


def violation(p):
    """How far a plan is from valid: the relative excess over the fall-off and OAR limits."""
    return max(0.0, p["shell_max"] / SHELL_LIMIT_Gy - 1) + max(0.0, p["oar_max"] / OAR_LIMIT_Gy - 1)


def margin(p):
    """The smallest relative margin to the fall-off and OAR limits (larger is safer)."""
    return min(1 - p["shell_max"] / SHELL_LIMIT_Gy, 1 - p["oar_max"] / OAR_LIMIT_Gy)


def _record(history, shots, p, step, action):
    on = sum(int(s["mask"].sum()) for s in shots)
    crossing = sum(int(np.sum(s["mask"] & (geometry(s["isocenter"], s["diameter"])["V"] > 0))) for s in shots)
    history.append(dict(p, it=len(history), step=step, action=action, on=on, crossing_on=crossing,
                        shots=len(shots), diameter=shots[0]["diameter"]))


def steps_1_and_2(goals, shot, history, label=""):
    """Steps 1 and 2 on a single shot. Returns the best shot found and whether it is valid."""
    g = geometry(shot["isocenter"], shot["diameter"])
    shot, tabu = make_shot(shot["isocenter"], shot["diameter"], shot["mask"]), set()
    p = goals.evaluate([shot])
    _record(history, [shot], p, 1, f"{label}step 1: T_rad to the PTV minimum")
    best_v, best_shot, stall = violation(p), shot, 0
    while not all(passes(p)) and stall < STALL_ITERATIONS:
        if p["oar_max"] > OAR_LIMIT_Gy:
            on = np.nonzero(shot["mask"] & (g["V"] > 0))[0]
            if len(on) == 0:
                break                                  # nothing left to block: step 2 cannot fix the OAR
            j = on[np.argmax(g["V"][on])]
            shot["mask"][j], action = False, f"block {beam_ids[j]} (V = {g['V'][j]:.1f} mm^3)"
            tabu.add(j)
        else:
            # Try the blocked beams in ranking order; a beam whose unblocking would break the OAR goal is
            # rejected (left blocked for good) and the next one is tried
            rejected, j = 0, None
            for c in [c for c in g["ranking"] if not shot["mask"][c] and c not in tabu]:
                shot["mask"][c] = True
                trial = goals.evaluate([shot])
                if trial["oar_max"] <= OAR_LIMIT_Gy:
                    j = c
                    break
                shot["mask"][c] = False
                tabu.add(c)
                rejected += 1
            if j is None:
                break                                  # no beam left that can be unblocked
            action = f"unblock {beam_ids[j]} (V = {g['V'][j]:.1f} mm^3)" + (
                f", {rejected} beam{'s' if rejected > 1 else ''} rejected (would break the OAR)" if rejected else "")
        p = goals.evaluate([shot])
        _record(history, [shot], p, 2, f"{label}step 2: {action} + step 1")
        if violation(p) < best_v - 1e-9:
            best_v, best_shot, stall = violation(p), make_shot(shot["isocenter"], shot["diameter"], shot["mask"]), 0
        else:
            stall += 1
    if all(passes(p)):
        return shot, True
    return best_shot, False


def _best_split(goals, shot_a, shot_b):
    """Try every time split between two shots; the valid split with the largest margin, else the closest."""
    rates = [goals.rates(shot_a), goals.rates(shot_b)]
    best = None
    for w in SPLITS:
        shots = [dict(shot_a, share=w), dict(shot_b, share=1 - w)]
        p = goals.evaluate(shots, rates=rates)
        key = (0, -margin(p)) if all(passes(p)) else (1, violation(p))
        if best is None or key < best[0]:
            best = (key, shots, p, w)
    return best[1], best[2], best[3]


def step_3_fractions(goals, shot, p):
    """Second fraction at the same isocenter: the beams aimed at the hottest shell and OAR points also blocked."""
    g = geometry(shot["isocenter"], shot["diameter"])
    r_beam = shot["diameter"] / 2
    aimed = np.zeros(len(u), dtype=bool)
    for hot in (p["hot_shell"], p["hot_oar"]):
        aimed |= distance_point_from_line(hot, g["S"], u) < r_beam
    shot_b = make_shot(shot["isocenter"], shot["diameter"], shot["mask"] & ~aimed)
    shots, p2, w = _best_split(goals, shot, shot_b)
    return shots, p2, (f"step 3: 2 fractions, 2nd blocks {int(np.sum(shot['mask'] & aimed))} beams aimed at the "
                       f"dose maxima, time split {w:.2f}/{1 - w:.2f}")


def step_4_isocenters(goals, shot):
    """Second shot with its isocenter moved away from the OAR (its own first-plan blocking), time split."""
    away = config.PTV_CENTER_mm - config.OAR_CENTER_mm
    away = away / np.linalg.norm(away)
    best = None
    for d in ISOCENTER_SHIFTS_mm:
        shot_b = make_shot(shot["isocenter"] + d * away, shot["diameter"])
        shots, p, w = _best_split(goals, shot, shot_b)
        key = (0, d) if all(passes(p)) else (1, violation(p))
        if best is None or key < best[0]:
            best = (key, shots, p, f"step 4: 2nd isocenter {d:g} mm away from the OAR, time split {w:.2f}/{1 - w:.2f}")
    return best[1], best[2], best[3]


def forward_plan(goals, start_shot, start_T_rad, use_steps=(3, 4, 5)):
    """The whole procedure from a starting plan. Returns (final shots, final goals, valid, history,
    escalation) where escalation records what each costly step gave when it was tried."""
    history, escalation = [], []
    _record(history, [start_shot], goals.evaluate([start_shot], T_rad=start_T_rad), 0,
            f"start: {start_shot['diameter']:g} mm first plan")
    shot, valid = steps_1_and_2(goals, start_shot, history)
    shots, p = [shot], goals.evaluate([shot])
    if valid:
        return shots, p, True, history, escalation
    stuck_shot, stuck_p = shot, p
    if abs(violation(stuck_p) - violation(history[-1])) > 1e-12:
        _record(history, [stuck_shot], stuck_p, 2, "step 2 stalled: back to its best plan")
    for step in use_steps:
        if step == 3:
            shots, p, action = step_3_fractions(goals, stuck_shot, stuck_p)
        elif step == 4:
            shots, p, action = step_4_isocenters(goals, stuck_shot)
        else:
            # New diameter: start again from its first plan and repeat the cycle of steps 1 and 2. A diameter
            # that fails is logged as one row; the cycle of the diameter that works is logged in full.
            for dd in [s * sign for s in DIAMETER_STEPS_mm for sign in (-1, 1)]:
                diameter = stuck_shot["diameter"] + dd
                sub = []
                shot5, ok = steps_1_and_2(goals, make_shot(stuck_shot["isocenter"], diameter), sub,
                                          label=f"step 5, {diameter:g} mm: ")
                shots, p = [shot5], goals.evaluate([shot5])
                action = f"step 5: {diameter:g} mm beams, then steps 1 and 2 ({len(sub) - 1} iterations)"
                if ok:
                    break
                _record(history, shots, p, 5, action + ", not valid")
        escalation.append(dict(p, step=step, action=action, valid=all(passes(p)),
                               cycle=sub if step == 5 else None))
        if step == 5 and all(passes(p)):
            for row in sub:                    # the repeated cycle at the new diameter
                history.append(dict(row, it=len(history), step=5))
        else:
            _record(history, shots, p, step, action)
        if all(passes(p)):
            return shots, p, True, history, escalation
    return shots, p, False, history, escalation
