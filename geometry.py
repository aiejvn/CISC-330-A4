"""
geometry.py - vector and 4x4 transformation helpers, and the line utilities of the Math Primer.

Points are column vectors and a 4x4 matrix acts from the left. F_a_from_b is the
transformation from frame b to frame a. Rotations follow the right-hand rule.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np


def normalize(vector):
    """Unit vector in the direction of `vector`."""
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def translation(d):
    """4x4 translation by d."""
    T = np.eye(4)
    T[:3, 3] = d
    return T


def rotation_x(angle_deg):
    """4x4 rotation about x."""
    a = np.radians(angle_deg)
    R = np.eye(4)
    R[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return R


def frame_from_three_points(A, B, C):
    """
    Frame of the points A, B, C given in some home frame (Math Primer):
        i = normalize(B - A),  k = normalize(i x (C - A)),  j = k x i,  O = (A + B + C) / 3
    Returns F_home_from_frame (4, 4): its columns are i, j, k and O in home coordinates.
    """
    A, B, C = (np.asarray(point, dtype=float) for point in (A, B, C))
    i = normalize(B - A)
    k = normalize(np.cross(i, C - A))
    j = np.cross(k, i)
    F = np.eye(4)
    F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = i, j, k, (A + B + C) / 3.0
    return F


def invert_rigid(F):
    """Inverse of a rigid transformation: [R^T, -R^T t]."""
    R, t = F[:3, :3], F[:3, 3]
    F_inv = np.eye(4)
    F_inv[:3, :3] = R.T
    F_inv[:3, 3] = -R.T @ t
    return F_inv


def apply_transform(F, points):
    """Apply a 4x4 transformation to one point (3,) or many points (N, 3)."""
    return np.asarray(points, dtype=float) @ F[:3, :3].T + F[:3, 3]


def transform_direction(F, directions):
    """
    Apply a 4x4 transformation to one direction (3,) or many (N, 3).
    A direction has no position, so only the rotation part of F acts on it.
    """
    return np.asarray(directions, dtype=float) @ F[:3, :3].T


def rotation_angle_axis(F):
    """
    Angle (deg) and unit axis of the rotation part R of F:
        cos(angle) = (trace(R) - 1) / 2,   axis = (R32 - R23, R13 - R31, R21 - R12) / (2 sin(angle))
    """
    R = F[:3, :3]
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return np.degrees(angle), axis / np.linalg.norm(axis)


def distance_point_from_line(A, P, v):
    """
    Distance of point A from the line through P with unit direction v (Math Primer):
        c = A - P,   distance = |c - (v.c) v| = sqrt(c.c - (v.c)^2)
    A or v may also hold many points or many directions as (N, 3) arrays.
    """
    c = np.asarray(A, dtype=float) - np.asarray(P, dtype=float)
    v = np.asarray(v, dtype=float)
    along = np.sum(c * v, axis=-1, keepdims=True)
    return np.linalg.norm(c - along * v, axis=-1)


def line_ellipsoid_intersection(P, v, center, semi_axes):
    """
    Where the line L = P + t v meets the axis-aligned ellipsoid
        ((x - xo)/a)^2 + ((y - yo)/b)^2 + ((z - zo)/c)^2 = 1.
    Putting L into this equation gives A t^2 + B t + C = 0 (Math Primer, line and sphere).
    Returns (t1, t2) with t1 <= t2, or None when the discriminant is negative (the line misses).
    """
    p = (np.asarray(P, dtype=float) - center) / semi_axes     # dividing by a, b, c turns the ellipsoid
    q = np.asarray(v, dtype=float) / semi_axes                # into a unit sphere at the origin
    A, B, C = q @ q, 2 * (p @ q), p @ p - 1
    discriminant = B * B - 4 * A * C
    if discriminant < -1e-12 * B * B:           # clearly below 0: the line misses
        return None
    root = np.sqrt(max(discriminant, 0.0))      # a line that only touches gives 0, up to round-off
    return (-B - root) / (2 * A), (-B + root) / (2 * A)
