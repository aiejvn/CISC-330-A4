"""
Task 1 test: the transformation F_MRI<-GK from the Gamma Knife frame to the MRI frame.

The fiducials of each case and every expected value are worked out on paper (written below):
  Case 1, pure translation: no tilt, and the slice cuts the frame at z_GK = 10 mm, where the MRI
          origin sits. Expected F_MRI<-GK = [I | (0, 0, -10)].
  Case 2, pure rotation: the assignment's fiducial table, "frame rotated +10 deg about MRI +X".
          Expected F_MRI<-GK = [Rx(10) | 0], up to the 0.01 mm rounding of the table.
  Case 3, rotation and translation: the assignment's table with 5 mm added to every x.
          Expected F_MRI<-GK = [Rx(10) | (5, 0, 0)].
In every case the nine fiducials, mapped back to F_GK, must lie on their rods. Case 3 also maps a
beam's position and direction: the position moves with the whole transformation, the direction
only turns with its rotation.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from registration import diagonal_point_gk, gk_to_mri_transform, distances_from_rods
from geometry import translation, rotation_x, rotation_angle_axis, apply_transform, transform_direction

COS10, SIN10 = np.cos(np.radians(10)), np.sin(np.radians(10))

shifted_table = {name: [x + 5.0, y, z] for name, (x, y, z) in config.FIDUCIALS_MRI_mm.items()}
P2_GK_TABLE = {"A": [-20.28, 115, -20.28], "R": [95, 0, 0], "L": [-95, 0, 0]}   # P2 in F_GK for Cases 2 and 3

TEST_CASES = [
    {"name": "Case 1: pure translation, slice at z_GK = 10 mm",
     "on_paper": ["Vertical rods keep their x and y: A1 (60,115,0), A3 (-60,115,0), R1 (95,60,0), R3 (95,-60,0), ...",
                  "Diagonals at z = 10: A2 x = z = 10, R2 and L2 y = -z = -10. So A2 (10,115,0), R2 (95,-10,0), L2 (-95,-10,0).",
                  "Anterior: d12 = 50, d23 = 70, t2 = L 50/120, P2 = (10,115,10). Right and left: d12 = 50, d23 = 70,",
                  "P2 = (95,-10,10) and (-95,-10,10). Every point moves down by 10: F = [I | (0,0,-10)]."],
     "fiducials": {"A1": [60, 115, 0], "A2": [10, 115, 0], "A3": [-60, 115, 0],
                   "R1": [95, 60, 0], "R2": [95, -10, 0], "R3": [95, -60, 0],
                   "L1": [-95, 60, 0], "L2": [-95, -10, 0], "L3": [-95, -60, 0]},
     "P2_gk": {"A": [10, 115, 10], "R": [95, -10, 10], "L": [-95, -10, 10]},
     "F": translation([0, 0, -10]), "tol_mm": 1e-9, "tol_R": 1e-12},

    {"name": "Case 2: pure rotation, the assignment's table (10 deg about +X)",
     "on_paper": ["Anterior: d12 = 60 - (-20.28) = 80.28, d23 = 39.72, t2 = 169.706 x 80.28 / 120 = 113.533,",
                  "P2 = (60,115,60) + t2 (-1,0,-1)/sqrt(2) = (-20.28,115,-20.28).",
                  "Right and left: d12 = d23 = 60.93, so P2 is the diagonal's middle, (95,0,0) and (-95,0,0).",
                  "F = [Rx(10) | 0]: Rx(10) = [[1,0,0],[0,0.98481,-0.17365],[0,0.17365,0.98481]].",
                  "The table is rounded to 0.01 mm, so we allow 0.01 mm and 0.001 in the rotation."],
     "fiducials": config.FIDUCIALS_MRI_mm,
     "P2_gk": P2_GK_TABLE,
     "F": rotation_x(10), "tol_mm": 0.01, "tol_R": 1e-3},

    {"name": "Case 3: rotation and translation, the table with x + 5 mm",
     "on_paper": ["Distances d12, d23 do not change, so the P2 points in F_GK are those of Case 2.",
                  "The three MRI points move by (5,0,0), so F = [Rx(10) | (5,0,0)]."],
     "fiducials": shifted_table,
     "P2_gk": P2_GK_TABLE,
     "F": translation([5, 0, 0]) @ rotation_x(10), "tol_mm": 0.01, "tol_R": 1e-3},
]

checks = CheckList("Task 1 test: the Gamma Knife to MRI transform F_MRI<-GK")
for case in TEST_CASES:
    checks.write()
    checks.write(case["name"])
    for line in case["on_paper"]:
        checks.write("  on paper: " + line)
    for key, localizer in config.N_LOCALIZERS.items():
        P1, P2, P3 = (case["fiducials"][name] for name in localizer["fiducials"])
        P2_gk = diagonal_point_gk(P1, P2, P3, localizer["start_mm"], localizer["end_mm"])[0]
        checks.check(f"P2 of localizer {key} in F_GK", case["P2_gk"][key], P2_gk, case["tol_mm"], "mm")
    F = gk_to_mri_transform(case["fiducials"])
    checks.check("rotation part of F_MRI<-GK", case["F"][:3, :3], F[:3, :3], case["tol_R"])
    checks.check("translation part of F_MRI<-GK", case["F"][:3, 3], F[:3, 3], case["tol_mm"], "mm")
    distances = distances_from_rods(F, case["fiducials"])
    checks.check("largest fiducial distance from its rod", 0.0, max(distances.values()), case["tol_mm"], "mm")

checks.write()
checks.write("Rotation of Case 2 as one angle and axis")
angle_deg, axis = rotation_angle_axis(gk_to_mri_transform(config.FIDUCIALS_MRI_mm))
checks.check("rotation angle", 10.0, angle_deg, 0.01, "deg")
checks.check("rotation axis", [1, 0, 0], axis, 1e-3)

checks.write()
checks.write("A beam position and direction moved with the Case 3 transformation")
checks.write("  on paper: position (0,0,100) -> Rx(10) (0,0,100) + (5,0,0) = (5, -100 sin10, 100 cos10) = (5,-17.365,98.481)")
checks.write("  on paper: direction (0,0,-1) -> Rx(10) (0,0,-1) = (0, sin10, -cos10) = (0,0.17365,-0.98481), no +5")
F = gk_to_mri_transform(shifted_table)
checks.check("beam position in F_MRI", [5, -100 * SIN10, 100 * COS10], apply_transform(F, [0, 0, 100]), 0.02, "mm")
checks.check("beam direction in F_MRI", [0, SIN10, -COS10], transform_direction(F, [0, 0, -1]), 1e-3)

checks.finish("test_task1_transform")
