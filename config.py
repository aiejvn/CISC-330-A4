"""
config.py - shared constants for Tasks 1 to 7.
Lengths in mm, angles in degrees, dose in Gy, time in minutes.
Values are from the assignment unless a comment says otherwise.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- Fiducial box (Task 1), in the Gamma Knife frame F_GK ----------------------------------
# Each N-shaped localizer is two vertical rods joined by a diagonal rod. The diagonal's START and
# END are from the assignment's table, and the vertical rods stand at those two ends.
# The MRI slice cuts the localizer in three dots, named as in the course slides:
# P1 on the vertical rod at the diagonal's START, P2 on the diagonal, P3 on the vertical rod at its END.
N_LOCALIZERS = {
    "A": {"fiducials": ("A1", "A2", "A3"), "start_mm": [60.0, 115.0, 60.0], "end_mm": [-60.0, 115.0, -60.0]},
    "R": {"fiducials": ("R3", "R2", "R1"), "start_mm": [95.0, -60.0, 60.0], "end_mm": [95.0, 60.0, -60.0]},
    "L": {"fiducials": ("L3", "L2", "L1"), "start_mm": [-95.0, -60.0, 60.0], "end_mm": [-95.0, 60.0, -60.0]},
}

# The nine fiducials localized in the annotated MRI slice (table "Fiducial coordinates (MRI RAS, mm)").
FIDUCIALS_MRI_mm = {
    "A1": [60.00, 116.77, 0.00], "A2": [-20.28, 116.77, 0.00], "A3": [-60.00, 116.77, 0.00],
    "R1": [95.00, 60.93, 0.00], "R2": [95.00, 0.00, 0.00], "R3": [95.00, -60.93, 0.00],
    "L1": [-95.00, 60.93, 0.00], "L2": [-95.00, 0.00, 0.00], "L3": [-95.00, -60.93, 0.00],
}

# ---- Patient model, in F_MRI (which coincides with F_GK during planning) -------------------
PTV_CENTER_mm = np.array([-30.0, 60.0, 0.0])
PTV_RADIUS_mm = 15.0
OAR_CENTER_mm = np.array([0.0, 50.0, 20.0])
OAR_RADIUS_mm = 15.0
HEAD_CENTER_mm = np.array([0.0, 0.0, 0.0])
HEAD_SEMI_AXES_mm = np.array([80.0, 100.0, 80.0])      # a, b, c along x, y, z
ISOCENTER_mm = PTV_CENTER_mm                           # single-isocenter plan: isocenter at the PTV center

# ---- Dose (Tasks 2 to 4) -------------------------------------------------------------------
D0_NOM_Gy_per_min = 0.01           # in the center of the pencil beam, when the Co-60 was commissioned
SERVICE_TIME_years = 2.1           # since commissioning
CO60_HALF_LIFE_years = 5.27        # T2 of cobalt-60, from the course slides
D100_Gy = 40.0                     # prescribed dose to the tumor (used from Task 13 on)

# DAF as (depth from skin, DAF) corner points: 0.5 at the skin (the DAF graph of the assignment), 1.0 at
# 20 mm and 0.5 at 120 mm (assignment text). The graph keeps the same straight line to 170 mm (0.25), and
# we continue it to 0 at 220 mm, deeper than any point in the head (at most 2b = 200 mm).
DAF_POINTS = [(0.0, 0.5), (20.0, 1.0), (120.0, 0.5), (220.0, 0.0)]
# RDF as (radial distance, RDF) corner points from the RDF graph of the assignment: 1 out to 7.5 mm,
# 0.5 at 15 mm, 0 from 22.5 mm. The graph drops to half at 15 mm, the radius of a 30 mm beam. For
# another beam diameter we stretch the graph along r by (beam radius) / (15 mm).
RDF_POINTS = [(0.0, 1.0), (7.5, 1.0), (15.0, 0.5), (22.5, 0.0)]
RDF_GRAPH_BEAM_RADIUS_mm = 15.0
# Table spacing: 1 mm as in the assignment, 0.5 mm for RDF so its corners are table entries, also for
# a stretched graph when the beam radius is a whole number of mm.
DAF_TABLE_STEP_mm = 1.0
RDF_TABLE_STEP_mm = 0.5

# ---- Beams (Tasks 5 to 7) ------------------------------------------------------------------
# The Excel file of the 201 beam directions that came with the assignment: five rings, A to E, with
# source polar angles of 84, 76.5, 69, 61.5 and 54 deg.
BEAM_FILE = os.path.join(CODE_DIR, "data", "Gamma_Knife_201_Beam_Directions_Longitude_Latitude.xlsx")
SOURCE_DISTANCE_mm = 401.0         # from every source to the isocenter (source coordinates in the Excel file)
# Beam radius. The beam diameter starts from the anatomy, the PTV diameter of 30 mm, and Task 14 adjusts
# it in 2 mm steps to meet the dose goals.
BEAM_RADIUS_mm = 15.0

OUTPUT_DIR = os.path.join(CODE_DIR, "outputs")
