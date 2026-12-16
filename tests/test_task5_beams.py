"""
Task 5 test: the unit directions of the 201 beams. Cases worked out on paper:
  Counts: 35, 39, 39, 44 and 44 beams on the five rings, 201 in all.
  Easy beams, u = -(sin phi cos theta, sin phi sin theta, cos phi):
    54 deg ring, azimuth 0:   u = (-sin54, 0, -cos54) = (-0.809017, 0, -0.587785)
    54 deg ring, azimuth 90:  u = (0, -sin54, -cos54) = (0, -0.809017, -0.587785)
    69 deg ring, azimuth 0:   u = (-sin69, 0, -cos69) = (-0.933580, 0, -0.358368)
  Every u has length 1, every u_z < 0 (all sources are above the isocenter), every source is
  401 mm from the isocenter, and every central line passes through the isocenter (distance 0).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from beams import beam_directions, source_positions
from geometry import distance_point_from_line

u, polar_deg, azimuth_deg = beam_directions()
sources = source_positions(u)
iso = config.ISOCENTER_mm


def beam_at(polar, azimuth):
    """Index of the beam on the given ring at the given azimuth."""
    return int(np.flatnonzero((polar_deg == polar) & np.isclose(azimuth_deg, azimuth))[0])


checks = CheckList("Task 5 test: beam directions")
checks.write()
checks.check("number of beams", 201, len(u), 0)
checks.check("beams on the 54, 61.5, 69, 76.5, 84 deg rings", [35, 39, 39, 44, 44],
             [np.sum(polar_deg == ring["polar_deg"]) for ring in config.BEAM_RINGS], 0)
checks.check("54 deg ring, azimuth 0", [-0.809017, 0, -0.587785], u[beam_at(54.0, 0.0)], 1e-6)
checks.check("54 deg ring, azimuth 90", [0, -0.809017, -0.587785], u[beam_at(54.0, 90.0)], 1e-6)
checks.check("69 deg ring, azimuth 0", [-0.933580, 0, -0.358368], u[beam_at(69.0, 0.0)], 1e-6)
checks.check("largest | |u| - 1 |", 0.0, np.max(np.abs(np.linalg.norm(u, axis=1) - 1)), 1e-12)
checks.check_true("every beam comes from above (u_z < 0)", np.all(u[:, 2] < 0))
checks.check("largest | source distance - 401 mm |", 0.0,
             np.max(np.abs(np.linalg.norm(sources - iso, axis=1) - config.SOURCE_DISTANCE_mm)), 1e-9, "mm")
checks.check("largest distance of the isocenter from a line", 0.0,
             np.max(distance_point_from_line(iso, sources, u)), 1e-9, "mm")
checks.finish("test_task5_beams")
