""" verify signed beam depth from skin entry point"""

import os
import numpy as np
import config
from beams import load_beams, beam_directions, source_positions, skin_entry_points
from dose import beam_depth_from_skin

beam_ids, polar_deg, longitude_deg = load_beams() # "A01" to "E35"
u = beam_directions(polar_deg, longitude_deg) # (201, 3)
E, t1 = skin_entry_points(source_positions(u), u) # (201, 3)
iso = config.ISOCENTER_mm

# Beam A01 (84 deg ring, longitude 273.75 deg)
u0, E0 = u[0], E[0]
perp = np.cross(u0, [0.0, 1.0, 0.0])
perp = perp / np.linalg.norm(perp)
expected_iso_depth = float(np.linalg.norm(iso - E0))

cases = [
    ("At skin entry point E", E0, 0.0),
    ("50 mm inside along beam", E0 + 50.0 * u0, 50.0),
    ("20 mm outside before skin", E0 - 20.0 * u0, -20.0),
    ("50 mm inside + 10 mm off-axis", E0 + 50.0 * u0 + 10.0 * perp, 50.0),
    ("At isocenter", iso, expected_iso_depth),
]

lines = ["Task 9: beam depth from skin for beam A01 (84 deg ring, longitude 273.75 deg)", ""]
lines.append(f"Skin entry E = {np.round(E0, 3).tolist()} mm")
lines.append("")
for label, pt, expected in cases:
    d = float(beam_depth_from_skin(pt, E0, u0))
    lines.append(f"  {label:<35s} expected = {expected:7.3f} mm   computed = {d:7.3f} mm")

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task9_beam_depth.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))