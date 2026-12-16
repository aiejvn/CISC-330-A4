"""
Task 3 test: the DAF lookup table. DAF is 0.5 at the skin, rises on a straight line to 1.0 at
20 mm, then falls on a straight line, 0.005 per mm, through 0.5 at 120 mm and 0.25 at 170 mm
(the end of the assignment's plot) to 0 at 220 mm. Cases worked out on paper:
  1 mm table: 221 entries from 0 to 220 mm, 1 mm apart.
  Entries: 0 -> 0.5, 10 -> 0.75, 20 -> 1, 70 -> 0.75, 120 -> 0.5, 170 -> 0.25.
  Between entries: 10.5 -> 0.5 + 0.025 x 10.5 = 0.7625, 70.25 -> 1 - 0.005 x 50.25 = 0.74875.
  Outside the table: -1 mm (before the skin) and 230 mm -> 0.
  10 mm table: 23 entries, and 15 mm -> 0.875 still exact, because the corners are entries.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
from dose_tables import daf_table, lookup

checks = CheckList("Task 3 test: DAF lookup table")
checks.write()
checks.write("1 mm table")
depths, values = table = daf_table(1.0)
checks.check("number of entries", 221, len(depths), 0)
checks.check("smallest and largest spacing", [1.0, 1.0], [np.diff(depths).min(), np.diff(depths).max()], 1e-12, "mm")
checks.check("entries at 0, 10, 20, 70, 120, 170 mm", [0.5, 0.75, 1.0, 0.75, 0.5, 0.25],
             values[[0, 10, 20, 70, 120, 170]], 1e-12)
checks.check("lookup at 10.5 and 70.25 mm", [0.7625, 0.74875], lookup(table, [10.5, 70.25]), 1e-12)
checks.check("lookup at -1 and 230 mm", [0.0, 0.0], lookup(table, [-1.0, 230.0]), 0)

checks.write()
checks.write("10 mm table")
coarse = daf_table(10.0)
checks.check("number of entries", 23, len(coarse[0]), 0)
checks.check("lookup at 15 mm", 0.875, lookup(coarse, 15.0), 1e-12)
checks.finish("test_task3_daf")
