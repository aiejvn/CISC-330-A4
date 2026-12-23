""" verify point dose from a single beam """

import os
import numpy as np
import config
from dose_tables import effective_dose_rate, daf_table, rdf_table, lookup
from beams import load_beams, beam_directions, source_positions, skin_entry_points
from dose import point_dose_one_beam, beam_depth_from_skin

D0 = effective_dose_rate(config.D0_NOM_Gy_per_min, config.SERVICE_TIME_years, config.CO60_HALF_LIFE_years)
DAF, RDF = daf_table(), rdf_table()

beam_ids, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
S = source_positions(u)
E, _ = skin_entry_points(S, u)
iso = config.ISOCENTER_mm

T_rad = 10.0  # test irradiation time (min)
u0, S0, E0 = u[0], S[0], E[0]
perp = np.cross(u0, [0.0, 1.0, 0.0])
perp = perp / np.linalg.norm(perp)

d_iso = float(beam_depth_from_skin(iso, E0, u0))
daf_iso = float(lookup(DAF, d_iso))

cases = [
    ("Isocenter (active)", iso, True, T_rad * D0 * daf_iso * 1.0),
    ("Isocenter (blocked)", iso, False, 0.0),
    ("15 mm off-axis at iso (RDF=0.5)", iso + 15.0 * perp, True, T_rad * D0 * daf_iso * 0.5),
    ("25 mm off-axis at iso (RDF=0.0)", iso + 25.0 * perp, True, 0.0),
    ("At 20 mm depth on axis (DAF=1.0)", E0 + 20.0 * u0, True, T_rad * D0 * 1.0 * 1.0),
]

lines = [
    f"Task 10: point dose from beam A01 (D0 = {D0:.7f} Gy/min, T_rad = {T_rad} min)",
    f"Depth at isocenter = {d_iso:.3f} mm, DAF(d_iso) = {daf_iso:.5f}",
    "",
]
for label, pt, active, expected in cases:
    dose = point_dose_one_beam(pt, S0, E0, u0, D0, T_rad, DAF, RDF, active=active)
    lines.append(f"  {label:<35s} expected = {expected:.6f} Gy   computed = {dose:.6f} Gy")

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task10_one_beam_dose.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))