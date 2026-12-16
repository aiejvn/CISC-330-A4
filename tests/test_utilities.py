"""
Tests of geometry.py, worked out on paper:
  Frame from A (0,0,0), B (1,0,0), C (0,1,0): i = (1,0,0), j = (0,1,0), k = (0,0,1), O = (1/3, 1/3, 0) (Math Primer).
  F = translation (1,2,3) after Rx(90): F^-1 F = I, a point (0,1,0) -> (1,2,4), a direction (0,1,0) -> (0,0,1).
  Rx(30) as angle and axis: 30 deg about (1,0,0).
  Distance of (0,3,4) from the z axis: 3. Of (5,0,0) and (1,1,7) from the same line at once: 5 and sqrt(2).
  Line from (-5,0,0) along +x against the ellipsoid with semi-axes (2,3,4) at the origin:
      meets it at x = -2 and x = 2, so t1 = 3 and t2 = 7.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
from geometry import (translation, rotation_x, frame_from_three_points, invert_rigid, apply_transform,
                      transform_direction, rotation_angle_axis, distance_point_from_line,
                      line_ellipsoid_intersection)

checks = CheckList("Tests of geometry.py")
checks.write()
F = frame_from_three_points([0, 0, 0], [1, 0, 0], [0, 1, 0])
checks.check("frame from three points: axes i, j, k", np.eye(3), F[:3, :3], 1e-12)
checks.check("frame from three points: origin O", [1 / 3, 1 / 3, 0], F[:3, 3], 1e-12, "mm")

F = translation([1, 2, 3]) @ rotation_x(90)
checks.check("F^-1 F", np.eye(4), invert_rigid(F) @ F, 1e-12)
checks.check("point (0,1,0) moved by F", [1, 2, 4], apply_transform(F, [0, 1, 0]), 1e-12, "mm")
checks.check("direction (0,1,0) moved by F", [0, 0, 1], transform_direction(F, [0, 1, 0]), 1e-12)

angle_deg, axis = rotation_angle_axis(rotation_x(30))
checks.check("Rx(30): angle and axis", [30, 1, 0, 0], [angle_deg, *axis], 1e-12)

checks.check("distance of (0,3,4) from the z axis", 3.0, distance_point_from_line([0, 3, 4], [0, 0, 0], [0, 0, 1]), 1e-12, "mm")
checks.check("two points from the z axis at once", [5, np.sqrt(2)],
             distance_point_from_line([[5, 0, 0], [1, 1, 7]], [0, 0, 0], [0, 0, 1]), 1e-12, "mm")

checks.check("line and ellipsoid (2,3,4): t1, t2", [3, 7],
             line_ellipsoid_intersection([-5, 0, 0], [1, 0, 0], np.zeros(3), np.array([2.0, 3.0, 4.0])), 1e-12, "mm")
checks.finish("test_utilities")
