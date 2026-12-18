"""
beams.py - Task 5: the unit direction of each pencil beam's central line, and Task 6: the skin
entry point of each beam.

The beams come from the assignment's Excel file of the 201 Gamma Knife beam directions. Each beam has
an ID (ring letter A to E and slot number), and its source has a polar angle theta (from +z) and a
longitude phi (from +x toward +y). The source sits at
    S = isocenter + 401 mm (sin theta cos phi, sin theta sin phi, cos theta),
and its beam travels from S toward the isocenter, along u = -(sin theta cos phi, sin theta sin phi, cos theta).
The MRI and Gamma Knife frames coincide during planning, so these are also in F_MRI.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import openpyxl
import config
from geometry import line_ellipsoid_intersection


def load_beams(path=config.BEAM_FILE):
    """
    The 201 beams of the Excel file, in the file's order (A01 to E35).
    Returns the beam IDs, the source polar angles theta (deg) and the source longitudes phi (deg).
    """
    rows = list(openpyxl.load_workbook(path, data_only=True)["Beam angles"].iter_rows(values_only=True))
    header_row = next(i for i, row in enumerate(rows) if row[0] == "Beam ID")
    header = rows[header_row]
    polar_column, longitude_column = header.index("Source polar θ (°)"), header.index("Source lon φ (°)")
    beams = [row for row in rows[header_row + 1:] if row[0]]
    beam_ids = [row[0] for row in beams]
    polar_deg = np.array([row[polar_column] for row in beams], dtype=float)
    longitude_deg = np.array([row[longitude_column] for row in beams], dtype=float)
    return beam_ids, polar_deg, longitude_deg


def beam_directions(polar_deg, longitude_deg):
    """Unit direction u (N, 3) of each beam's central line, pointing inward from the source to the isocenter."""
    theta, phi = np.radians(polar_deg), np.radians(longitude_deg)
    return -np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=1)


def source_positions(u, isocenter=config.ISOCENTER_mm, distance_mm=config.SOURCE_DISTANCE_mm):
    """Source of each beam: S = isocenter - distance u. Returns (N, 3) in mm."""
    return isocenter - distance_mm * np.asarray(u)


def skin_entry_points(starts, u, center=config.HEAD_CENTER_mm, semi_axes=config.HEAD_SEMI_AXES_mm):
    """
    Skin entry point E of each line L = S + t u that starts at S and runs along u: the first point
    where it meets the head ellipsoid, at the smaller root t1 of the quadratic.
    starts and u are (N, 3). Returns E (N, 3) and t1 (N,), the distance from S to E in mm.
    A line that misses the head, or starts inside it, has no entry point ahead of it and gets NaN.
    """
    starts, u = np.atleast_2d(starts), np.atleast_2d(u)
    E = np.full(starts.shape, np.nan)
    t1 = np.full(len(starts), np.nan)
    for j, (S, direction) in enumerate(zip(starts, u)):
        roots = line_ellipsoid_intersection(S, direction, center, semi_axes)
        if roots is None or roots[0] < 0:
            continue
        t1[j] = roots[0]
        E[j] = S + t1[j] * direction
    return E, t1
