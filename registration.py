"""
registration.py - Task 1: the transformation F_MRI<-GK from the Gamma Knife frame to the MRI frame.

The MRI slice cuts each N-shaped localizer in three dots P1, P2, P3 (course slides). P1 and P3
lie on the vertical rods and P2 on the diagonal rod. The vertical rods are parallel, so where P2
sits between P1 and P3 tells where the slice crossed the diagonal:
    t2 = L d12 / (d12 + d23),   P2 = A2 + t2 v2   (in F_GK)
where d12 = |P2 - P1|, d23 = |P3 - P2|, L is the diagonal's length, A2 its START and v2 its unit
direction. The anterior, right and left localizers give three points P2 known in both F_GK and
F_MRI. Each set defines one frame F_mar (frame from three points), and
    F_MRI<-GK = F_MRI<-mar F_mar<-GK,   where F_mar<-GK = (F_GK<-mar)^-1.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import config
from geometry import normalize, frame_from_three_points, invert_rigid, apply_transform, distance_point_from_line


def diagonal_point_gk(P1_mri, P2_mri, P3_mri, start_gk, end_gk):
    """
    P2 in F_GK from the three dots of one localizer in F_MRI and the diagonal's START and END in F_GK.
    Returns (P2_gk, d12, d23, t2), lengths in mm.
    """
    P1_mri, P2_mri, P3_mri, start_gk, end_gk = (np.asarray(p, dtype=float)
                                                for p in (P1_mri, P2_mri, P3_mri, start_gk, end_gk))
    d12 = np.linalg.norm(P2_mri - P1_mri)
    d23 = np.linalg.norm(P3_mri - P2_mri)
    L = np.linalg.norm(end_gk - start_gk)
    v2 = (end_gk - start_gk) / L
    t2 = L * d12 / (d12 + d23)
    return start_gk + t2 * v2, d12, d23, t2


def gk_to_mri_transform(fiducials_mri_mm):
    """
    F_MRI_from_GK (4, 4) from the nine fiducials {"A1": (3,), ...} localized in the MRI slice.
    The localizers are always taken in the order anterior, right, left.
    """
    points_gk, points_mri = [], []
    for localizer in config.N_LOCALIZERS.values():
        P1, P2, P3 = (fiducials_mri_mm[name] for name in localizer["fiducials"])
        P2_gk = diagonal_point_gk(P1, P2, P3, localizer["start_mm"], localizer["end_mm"])[0]
        points_gk.append(P2_gk)
        points_mri.append(P2)
    F_gk_from_mar = frame_from_three_points(*points_gk)
    F_mri_from_mar = frame_from_three_points(*points_mri)
    return F_mri_from_mar @ invert_rigid(F_gk_from_mar)


def distances_from_rods(F_mri_from_gk, fiducials_mri_mm):
    """
    Marker-to-model agreement: each fiducial mapped back to F_GK, and its distance (mm) from the
    rod it lies on. Returns {"A1": distance, ...}.
    """
    F_gk_from_mri = invert_rigid(F_mri_from_gk)
    distances = {}
    for localizer in config.N_LOCALIZERS.values():
        start, end = np.asarray(localizer["start_mm"]), np.asarray(localizer["end_mm"])
        vertical = np.array([0.0, 0.0, 1.0])
        rods = [(start, vertical), (start, normalize(end - start)), (end, vertical)]   # P1, P2, P3 rods
        for name, (point_on_rod, direction) in zip(localizer["fiducials"], rods):
            dot_gk = apply_transform(F_gk_from_mri, fiducials_mri_mm[name])
            distances[name] = float(distance_point_from_line(dot_gk, point_on_rod, direction))
    return distances
