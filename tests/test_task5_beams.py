"""
Task 5 test: the unit directions of the 201 beams of the assignment's Excel file. Cases worked out on paper:
  Counts: rings A to E (polar angles 84, 76.5, 69, 61.5, 54 deg) hold 44, 44, 39, 39 and 35 beams, 201 in all.
  Easy beams, u = -(sin theta cos phi, sin theta sin phi, cos theta):
    54 deg ring, longitude 0:   u = (-sin54, 0, -cos54) = (-0.809017, 0, -0.587785)
    54 deg ring, longitude 90:  u = (0, -sin54, -cos54) = (0, -0.809017, -0.587785)
    69 deg ring, longitude 0:   u = (-sin69, 0, -cos69) = (-0.933580, 0, -0.358368)
  The Excel file also lists each source's x, y, z (sheet "Source XYZ", isocenter at the origin), and
  u must point from there to the origin: u = -source / |source|.
  Every u has length 1, every u_z < 0 (all sources are above the isocenter), every source is
  401 mm from the isocenter, and every central line passes through the isocenter (distance 0).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
import openpyxl
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from beams import load_beams, beam_directions, source_positions
from geometry import distance_point_from_line

beam_ids, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
sources = source_positions(u)
iso = config.ISOCENTER_mm
rings = np.array([beam_id[0] for beam_id in beam_ids])

# Source x, y, z from the second sheet of the Excel file, in the same beam order.
xyz_rows = list(openpyxl.load_workbook(config.BEAM_FILE, data_only=True)["Source XYZ"].iter_rows(values_only=True))
first_row = next(i for i, row in enumerate(xyz_rows) if row[0] == "Beam ID") + 1
xyz_ids = [row[0] for row in xyz_rows[first_row:] if row[0]]
sources_xyz = np.array([row[1:4] for row in xyz_rows[first_row:] if row[0]], dtype=float)


def beam_at(polar, longitude):
    """Index of the beam on the given ring at the given longitude."""
    return int(np.flatnonzero((polar_deg == polar) & np.isclose(longitude_deg, longitude))[0])


checks = CheckList("Task 5 test: beam directions")
checks.write()
checks.check("number of beams", 201, len(u), 0)
checks.check("beams on rings A, B, C, D, E", [44, 44, 39, 39, 35], [np.sum(rings == ring) for ring in "ABCDE"], 0)
checks.check("polar angles of rings A to E", [84, 76.5, 69, 61.5, 54],
             [polar_deg[rings == ring][0] for ring in "ABCDE"], 0, "deg")
for polar, longitude, u_on_paper in [(54.0, 0.0, [-0.809017, 0, -0.587785]), (54.0, 90.0, [0, -0.809017, -0.587785]),
                                     (69.0, 0.0, [-0.933580, 0, -0.358368])]:
    j = beam_at(polar, longitude)
    checks.check(f"beam {beam_ids[j]}: {polar:g} deg ring, longitude {longitude:g}", u_on_paper, u[j], 1e-6)
checks.check_true("same beam order in both sheets of the Excel file", xyz_ids == beam_ids)
checks.check("largest difference from u = -source / |source|", 0.0,
             np.max(np.abs(u + sources_xyz / np.linalg.norm(sources_xyz, axis=1, keepdims=True))), 1e-12)
checks.check("largest | |u| - 1 |", 0.0, np.max(np.abs(np.linalg.norm(u, axis=1) - 1)), 1e-12)
checks.check_true("every beam comes from above (u_z < 0)", np.all(u[:, 2] < 0))
checks.check("largest | source distance - 401 mm |", 0.0,
             np.max(np.abs(np.linalg.norm(sources - iso, axis=1) - config.SOURCE_DISTANCE_mm)), 1e-9, "mm")
checks.check("largest distance of the isocenter from a line", 0.0,
             np.max(distance_point_from_line(iso, sources, u)), 1e-9, "mm")
checks.finish("test_task5_beams")
