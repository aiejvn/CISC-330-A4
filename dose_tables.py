"""
dose_tables.py - Task 2: the effective dose rate, and Tasks 3 and 4: the lookup tables of the
Dose Absorption Function DAF(d) and the Radial Dose Function RDF(r).

Course slides: D(d, r) = D0 DAF(d) RDF(r), with d the depth from the skin along the beam and r the
distance from the beam's central line. Both functions are straight lines between corner points
(config.DAF_POINTS and config.RDF_POINTS). A table samples one of them every `step_mm`, and a lookup
reads the value between two entries on a straight line.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import numpy as np
import config


def effective_dose_rate(D0_nom, years, half_life_years):
    """Dose rate after `years` of Co-60 decay: D0 = D0_nom * 0.5^(years / T2). Same unit as D0_nom."""
    return D0_nom * 0.5 ** (years / half_life_years)


def make_table(corner_points, step_mm):
    """
    Lookup table (positions_mm, values) from 0 to the last corner point, every step_mm.
    The last corner point is always an entry, even when step_mm does not divide its position.
    """
    positions, values = zip(*corner_points)
    end = positions[-1]
    n_steps = int(np.ceil(end / step_mm - 1e-9))
    table_positions = np.minimum(np.arange(n_steps + 1) * step_mm, end)
    return table_positions, np.interp(table_positions, positions, values)


def daf_table(step_mm=config.DAF_TABLE_STEP_mm):
    """DAF lookup table over depths from 0 to 220 mm."""
    return make_table(config.DAF_POINTS, step_mm)


def rdf_table(step_mm=config.RDF_TABLE_STEP_mm, beam_radius_mm=config.BEAM_RADIUS_mm):
    """
    RDF lookup table of a beam with the given radius, from 0 to the end of the RDF.
    The assignment's graph is for a 15 mm beam radius, so it is stretched along r by beam_radius_mm / 15 mm.
    """
    stretch = beam_radius_mm / config.RDF_GRAPH_BEAM_RADIUS_mm
    return make_table([(radius * stretch, value) for radius, value in config.RDF_POINTS], step_mm)


def lookup(table, x_mm):
    """
    Table value at x_mm (one number or an array), on a straight line between the two nearest entries.
    Outside the table the value is 0: no tissue before the skin, and no dose past the end of DAF or RDF.
    """
    positions, values = table
    return np.interp(x_mm, positions, values, left=0.0, right=0.0)
