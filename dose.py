""" 
radial distance from beam, depth from skin, point dose from one beam, and point dose from all active beams. 

"""

import numpy as np
import config
from geometry import distance_point_from_line
from dose_tables import lookup

def radial_distance_from_beam(point, source, u):
    """ Shortest (peripendicular) distance r (mm) from point(s) to the beam centerline(s) passing through source(s) with unit direction(s) u. """

    return distance_point_from_line(point, source, u)

def beam_depth_from_skin(point, entry_point, u):
    """Signed depth d (mm) of point(s) along the beam from the skin entry point E:
    d = (P-E)*u
    d = 0 at the skin, d > 0 inside the head along u, d < 0 before the skin entry """

    diff = np.asarray(point, dtype=float) - np.asarray(entry_point, dtype=float)
    u = np.asarray(u, dtype=float)
    return np.sum(diff * u, axis=-1)

def point_dose_one_beam(point, source, entry_point, u, D0, T_rad, daf_tbl, rdf_tbl, active=True):
    """ Dose (Gy) at 'point' from a single beam. Returns 0.0 if the beam is blocked """
    
    if not active:
        return 0.0

    r = radial_distance_from_beam(point, source, u)
    d = beam_depth_from_skin(point, entry_point, u)

    daf_val = lookup(daf_tbl, d)
    rdf_val = lookup(rdf_tbl, r)

    return float(T_rad * D0 * daf_val * rdf_val)

def point_dose_all_beams(points, sources, entry_points, u, beam_mask, D0, T_rad, daf_tbl, rdf_tbl):
    """ Total dose (Gy) at on epoint (3,) or many points (N,3) form all active beams where beam_mask is True"""

    mask = np.asarray(beam_mask, dtype=bool)
    P = np.atleast_2d(np.asarray(points, dtype=float)) # (N,3)

    if not np.any(mask):
        res = np.zeros(P.shape[0])
        return float(res[0]) if np.ndim(points)==1 else res

    S_on = np.asarray(sources, dtype=float)[mask] # (M,3)
    E_on = np.asarray(entry_points, dtype=float)[mask]  # (M, 3)
    U_on = np.asarray(u, dtype=float)[mask]             # (M, 3)

    r = radial_distance_from_beam(P[:, None, :], S_on[None, :, :], U_on[None, :, :])
    d = beam_depth_from_skin(P[:, None, :], E_on[None, :, :], U_on[None, :, :])

    daf_vals = lookup(daf_tbl, d)
    rdf_vals = lookup(rdf_tbl, r)

    doses = T_rad * D0 * np.sum(daf_vals * rdf_vals, axis=1)
    return float(doses[0]) if np.ndim(points)==1 else doses