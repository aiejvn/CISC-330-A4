"""
beam_safety.py - Task 7: how much of the OAR each beam crosses, the safety ranking of the 201
beams, and the beam mask (True = beam on, False = blocked) used by the plan.

Each beam is a cylinder of radius r_b around its central line, and the OAR is a sphere of radius R.
Looking down the beam (the beam's eye view of the course slides), the beam is a disc of radius r_b
and the OAR is a disc of radius R whose center is at distance h from the beam's central line.
A thin strip of the beam at distance rho from the OAR center crosses 2 sqrt(R^2 - rho^2) of OAR,
so the intersection volume is that length added up over the overlap of the two discs:
    V = sum over the overlap of 2 sqrt(R^2 - rho^2) dA
The beam runs through the whole head, so V counts the OAR on both sides of the isocenter.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import config
from geometry import distance_point_from_line


def intersection_volume(h_mm, r_beam_mm, R_mm, step_mm=0.1):
    """
    Volume (mm^3) of a sphere of radius R inside a cylinder of radius r_beam whose central line
    passes at distance h from the sphere's center. The sum runs over a step_mm grid in the beam's eye view.
    """
    grid = np.arange(-R_mm + step_mm / 2, R_mm, step_mm)
    x, y = np.meshgrid(grid, grid)              # OAR center at (0, 0), beam central line at (h, 0)
    rho_squared = x ** 2 + y ** 2
    overlap = (rho_squared < R_mm ** 2) & ((x - h_mm) ** 2 + y ** 2 < r_beam_mm ** 2)
    chord = 2 * np.sqrt(R_mm ** 2 - rho_squared[overlap])
    return chord.sum() * step_mm ** 2


def beam_safety(u, r_beam_mm=config.BEAM_RADIUS_mm, isocenter=config.ISOCENTER_mm,
                oar_center=config.OAR_CENTER_mm, oar_radius=config.OAR_RADIUS_mm):
    """
    For every beam (u is (N, 3)): h, the distance (mm) of the OAR center from the beam's central line
    through the isocenter, and V, the beam-OAR intersection volume (mm^3). Returns h (N,), V (N,).
    """
    h = distance_point_from_line(oar_center, isocenter, u)
    V = np.array([intersection_volume(h_j, r_beam_mm, oar_radius) for h_j in h])
    return h, V


def safety_ranking(h, V):
    """
    Beam indices from the safest to the least safe: by intersection volume, and among beams with the
    same volume (all the beams that miss the OAR have 0) the one passing farther from the OAR first.
    """
    return np.lexsort((-h, V))


def initial_beam_mask(V):
    """The first plan: a beam is on only if it misses the OAR (V = 0)."""
    return V == 0


def unblock_least_unsafe(V, ranking, k):
    """The first plan with its k least unsafe blocked beams turned back on (smallest V first)."""
    mask = initial_beam_mask(V)
    blocked_in_rank_order = [j for j in ranking if not mask[j]]
    mask[blocked_in_rank_order[:k]] = True
    return mask
