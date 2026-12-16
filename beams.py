"""
beams.py - Task 5: the unit direction of each pencil beam's central line, and Task 6: the skin
entry point of each beam.

The MRI and Gamma Knife frames coincide during planning, so these are also in F_MRI.
A source at polar angle phi (from +z) and azimuth theta (from +x toward +y) sits at
    S = isocenter + 401 mm (sin phi cos theta, sin phi sin theta, cos phi),
and its beam travels from S toward the isocenter, along u = -(sin phi cos theta, sin phi sin theta, cos phi).
Beams are numbered ring by ring (54 deg ring first), and by azimuth within a ring.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import config
from geometry import line_ellipsoid_intersection


def beam_directions(rings=config.BEAM_RINGS):
    """
    Unit direction u of every beam's central line, pointing inward from the source to the isocenter.
    Returns u (N, 3), polar_deg (N,) and azimuth_deg (N,).
    """
    u, polar_deg, azimuth_deg = [], [], []
    for ring in rings:
        n_places = round(360 / ring["step_deg"])
        for k in range(n_places):
            azimuth = ring["first_deg"] + k * ring["step_deg"]
            if np.any(np.isclose(azimuth, ring["empty_deg"])):
                continue
            phi, theta = np.radians(ring["polar_deg"]), np.radians(azimuth)
            u.append(-np.array([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]))
            polar_deg.append(ring["polar_deg"])
            azimuth_deg.append(azimuth)
    return np.array(u), np.array(polar_deg), np.array(azimuth_deg)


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
