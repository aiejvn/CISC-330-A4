""" verify point dose summed over all active beams """

import os
import numpy as np
import config
from dose_tables import effective_dose_rate, daf_table, rdf_table
from beams import load_beams, beam_directions, source_positions, skin_entry_points
from beam_safety import beam_safety, initial_beam_mask
from dose import point_dose_one_beam, point_dose_all_beams

D0 = effective_dose_rate(config.D0_NOM_Gy_per_min, config.SERVICE_TIME_years, config.CO60_HALF_LIFE_years)
DAF, RDF = daf_table(), rdf_table()

beam_ids, polar_deg, lonitude_deg = load_beams()
u = beam_directions(polar_deg, lonitude_deg)
S = source_positions(u)
E, _ = skin_entry_points(S, u)
h, V = beam_safety(u)
mask_init = initial_beam_mask(V)
iso = config.ISOCENTER_mm

T_rad = 1.0  # Gy/min when T_rad = 1.0

# 1 active beam
mask_1 = np.zeros(len(u), dtype=bool)
mask_1[0] = True
d1_all = point_dose_all_beams(iso, S, E, u, mask_1, D0, T_rad, DAF, RDF)
d1_one = point_dose_one_beam(iso, S[0], E[0], u[0], D0, T_rad, DAF, RDF, active=True)

# 2 active beams (beam 0 and beam 10)
mask_2 = np.zeros(len(u), dtype=bool)
mask_2[[0, 10]] = True
d2_all = point_dose_all_beams(iso, S, E, u, mask_2, D0, T_rad, DAF, RDF)
d2_sum = (point_dose_one_beam(iso, S[0], E[0], u[0], D0, T_rad, DAF, RDF, active=True)
          + point_dose_one_beam(iso, S[10], E[10], u[10], D0, T_rad, DAF, RDF, active=True))

# Initial plan (118 active beams)
dose_rate_iso_init = point_dose_all_beams(iso, S, E, u, mask_init, D0, T_rad, DAF, RDF)
T_est = config.D100_Gy / dose_rate_iso_init

lines = [
    f"Task 11: point dose from all active beams at isocenter (T_rad = {T_rad} min)",
    "",
    f"  1 beam active:   sum = {d1_all:.7f} Gy   single = {d1_one:.7f} Gy",
    f"  2 beams active:  sum = {d2_all:.7f} Gy   manual = {d2_sum:.7f} Gy",
    f"  Initial mask ({int(np.sum(mask_init))} beams on, {int(np.sum(~mask_init))} blocked):",
    f"    dose rate at isocenter = {dose_rate_iso_init:.6f} Gy/min",
    f"    approx time for {config.D100_Gy:.1f} Gy at isocenter = {T_est:.2f} min",
]

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task11_all_beams_dose.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))