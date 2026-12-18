"""
Task 4 test: the RDF lookup table. For the 30 mm beam, RDF is 1 from the beam center out to 7.5 mm,
then falls on a straight line to 0.5 at 15 mm and 0 at 22.5 mm (1/15 per mm). Cases worked out on paper:
  0.5 mm table: 46 entries from 0 to 22.5 mm, 0.5 mm apart, so all corners are entries.
  Entries: 0 -> 1, 7.5 -> 1, 11.25 -> 0.75, 15 -> 0.5, 22.5 -> 0.
  Between entries: 7.25 -> 1 (flat part), 18.75 -> 0.25.
  Outside the table: 30 mm -> 0.
  1 mm table: the corner at 7.5 mm falls between the entries 7 (1.0) and 8 (0.96667), so the
  lookup there gives (1 + 0.96667) / 2 = 0.98333 instead of 1. This is why RDF uses 0.5 mm.
  28 mm beam (radius 14 mm): the graph stretched by 14/15, so 1 out to 7 mm, 0.5 at 14 mm and 0 from
  21 mm. Lookup at 10.5 mm, halfway between 7 and 14: 0.75. The table ends at 21 mm (43 entries).

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
from dose_tables import rdf_table, lookup

checks = CheckList("Task 4 test: RDF lookup table")
checks.write()
checks.write("0.5 mm table")
radii, values = table = rdf_table(step_mm=0.5)
checks.check("number of entries", 46, len(radii), 0)
checks.check("smallest and largest spacing", [0.5, 0.5], [np.diff(radii).min(), np.diff(radii).max()], 1e-12, "mm")
checks.check("lookup at 0, 7.5, 11.25, 15, 22.5 mm", [1.0, 1.0, 0.75, 0.5, 0.0],
             lookup(table, [0.0, 7.5, 11.25, 15.0, 22.5]), 1e-12)
checks.check("lookup at 7.25 and 18.75 mm", [1.0, 0.25], lookup(table, [7.25, 18.75]), 1e-12)
checks.check("lookup at 30 mm", 0.0, lookup(table, 30.0), 0)

checks.write()
checks.write("1 mm table")
coarse = rdf_table(step_mm=1.0)
checks.check("number of entries (0 to 22, and 22.5)", 24, len(coarse[0]), 0)
checks.check("lookup at the corner 7.5 mm", 0.983333, lookup(coarse, 7.5), 1e-6, note="exact value is 1")

checks.write()
checks.write("28 mm beam, 0.5 mm table")
beam_28 = rdf_table(step_mm=0.5, beam_radius_mm=14.0)
checks.check("number of entries, last entry", [43, 21.0], [len(beam_28[0]), beam_28[0][-1]], 1e-12)
checks.check("lookup at 0, 7, 10.5, 14, 21 mm", [1.0, 1.0, 0.75, 0.5, 0.0],
             lookup(beam_28, [0.0, 7.0, 10.5, 14.0, 21.0]), 1e-12)
checks.finish("test_task4_rdf")
