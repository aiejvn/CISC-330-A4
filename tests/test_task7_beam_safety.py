"""
Task 7 test: beam-OAR intersection volume, the safety ranking and the beam mask. OAR radius R = 15 mm.
Cases worked out on paper:
  Intersection volume V(h, r_b):
    h = 0, r_b = 15: the beam holds the whole OAR, (4/3) pi 15^3 = 14137.17 mm^3.
    h = 10, r_b = 40: also the whole OAR, since h + R = 25 < r_b.
    h = 0, r_b = 7.5: the OAR minus everything farther than 7.5 mm from the line through its center,
        (4/3) pi (R^3 - (R^2 - r_b^2)^(3/2)) = (4/3) pi (3375 - 168.75^1.5) = 4954.81 mm^3.
    h = 30 = r_b + R (the beam just touches) and h = 37: 0.
  h of the 54 deg ring beam at longitude 0: u = (-0.809017, 0, -0.587785), OAR - isocenter = (30, -10, 20),
    u.(30,-10,20) = -36.0262, h = sqrt(1400 - 36.0262^2) = 10.105 mm.
  A beam touches the OAR exactly when h < r_b + R = 30 mm, so counting V > 0 and counting h < 30
    must give the same number.
  Ranking: V never decreases along it, and among the beams with V = 0, h never increases.
    V depends only on h and shrinks as h grows, so the ranking is the beams sorted by h, largest first.
  Mask: the first plan turns on the beams with V = 0. Unblocking k = 3 turns on the next three beams
    of the ranking, and a k larger than the number of blocked beams turns on all 201.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from beams import load_beams, beam_directions
from beam_safety import intersection_volume, beam_safety, safety_ranking, initial_beam_mask, unblock_least_unsafe

R = config.OAR_RADIUS_mm
WHOLE_OAR = 4 / 3 * np.pi * R ** 3

checks = CheckList("Task 7 test: beam safety")
checks.write()
checks.write("Intersection volume")
checks.check("h = 0, r_b = 15: whole OAR", WHOLE_OAR, intersection_volume(0, 15, R), 10, "mm^3")
checks.check("h = 10, r_b = 40: whole OAR", WHOLE_OAR, intersection_volume(10, 40, R), 10, "mm^3")
checks.check("h = 0, r_b = 7.5", 4954.81, intersection_volume(0, 7.5, R), 10, "mm^3")
checks.check("h = 30 and h = 37, r_b = 15: no overlap", [0, 0],
             [intersection_volume(30, 15, R), intersection_volume(37, 15, R)], 0, "mm^3")

checks.write()
checks.write(f"All 201 beams, r_b = {config.BEAM_RADIUS_mm:g} mm")
beam_ids, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
h, V = beam_safety(u)
first_beam = np.flatnonzero((polar_deg == 54.0) & (longitude_deg == 0.0))[0]
checks.check(f"h of beam {beam_ids[first_beam]}, 54 deg ring at longitude 0", 10.105, h[first_beam], 1e-3, "mm")
checks.check(f"beams with V > 0 vs beams with h < {config.BEAM_RADIUS_mm + R:g} mm", np.sum(h < config.BEAM_RADIUS_mm + R), np.sum(V > 0), 0)
ranking = safety_ranking(h, V)
checks.check_true("V never decreases along the ranking", np.all(np.diff(V[ranking]) >= 0))
safe_in_order = ranking[V[ranking] == 0]
checks.check_true("among beams with V = 0, h never increases", np.all(np.diff(h[safe_in_order]) <= 0))
checks.check_true("the ranking is the beams sorted by h, largest first", np.all(np.diff(h[ranking]) <= 0))

checks.write()
checks.write("Beam mask")
mask = initial_beam_mask(V)
n_safe = int(np.sum(V == 0))
checks.check("beams on in the first plan", n_safe, np.sum(mask), 0)
mask3 = unblock_least_unsafe(V, ranking, 3)
checks.check_true("k = 3 turns on the next three beams of the ranking",
                  set(np.flatnonzero(mask3 & ~mask)) == set(ranking[n_safe:n_safe + 3]))
checks.check("k = 500: every beam on", 201, np.sum(unblock_least_unsafe(V, ranking, 500)), 0)
checks.finish("test_task7_beam_safety")
