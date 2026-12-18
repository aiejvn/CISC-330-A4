"""
Task 6 test: skin entry points on the head ellipsoid (a, b, c) = (80, 100, 80) mm at the origin.
Lines L = S + t u worked out on paper:
  Straight down from (0, 0, 300): enters at the top of the head, (0, 0, 80), t1 = 220.
  Along +x from (-300, 0, 0): enters at the side, (-80, 0, 0), t1 = 220.
  Straight down from (-30, 60, 300), through the isocenter:
      z = 80 sqrt(1 - (30/80)^2 - (60/100)^2) = 80 sqrt(0.499375) = 56.533, t1 = 300 - 56.533 = 243.467.
  Along +x from (-300, 0, 80): just touches the top of the head at (0, 0, 80), t1 = 300 (one root).
  Along +x from (-300, 0, 100): misses the head, so no entry point (NaN).
  Starting at the isocenter, inside the head: no entry point ahead of it (NaN).
Then all 201 beams from their sources: each entry point lies on the ellipsoid, and it comes
before the isocenter (0 < t1 < 401 mm).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from beams import load_beams, beam_directions, source_positions, skin_entry_points

DOWN, ALONG_X = [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]
TEST_LINES = [
    ("straight down onto the top of the head", [0, 0, 300], DOWN, [0, 0, 80], 220.0),
    ("along +x onto the side of the head", [-300, 0, 0], ALONG_X, [-80, 0, 0], 220.0),
    ("straight down through the isocenter", [-30, 60, 300], DOWN, [-30, 60, 56.533], 243.467),
    ("just touching the top (one root)", [-300, 0, 80], ALONG_X, [0, 0, 80], 300.0),
]

checks = CheckList("Task 6 test: skin entry points")
checks.write()
for label, start, direction, E_on_paper, t1_on_paper in TEST_LINES:
    E, t1 = skin_entry_points(start, direction)
    checks.check(label, E_on_paper, E[0], 1e-3, "mm", note=f"t1 {t1[0]:.3f} (on paper {t1_on_paper})")
E, t1 = skin_entry_points([-300, 0, 100], ALONG_X)
checks.check_true("line passing above the head: no entry point", np.all(np.isnan(E)))
E, t1 = skin_entry_points(config.ISOCENTER_mm, DOWN)
checks.check_true("line starting inside the head: no entry point", np.all(np.isnan(E)))

checks.write()
checks.write("All 201 beams")
_, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
E, t1 = skin_entry_points(source_positions(u), u)
a, b, c = config.HEAD_SEMI_AXES_mm
on_surface = (E[:, 0] / a) ** 2 + (E[:, 1] / b) ** 2 + (E[:, 2] / c) ** 2 - 1
checks.check("largest |(x/a)^2 + (y/b)^2 + (z/c)^2 - 1|", 0.0, np.max(np.abs(on_surface)), 1e-12)
checks.check_true("every entry point is before the isocenter", np.all((t1 > 0) & (t1 < config.SOURCE_DISTANCE_mm)),
                  f"t1 from {t1.min():.1f} to {t1.max():.1f} mm")
checks.finish("test_task6_skin_entry")
