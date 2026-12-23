""" Verify radial distance from beam centerline """

import os
import numpy as np
import config
from beams import load_beams, beam_directions, source_positions
from dose import radial_distance_from_beam

beam_ids, polar_deg, longitude_deg = load_beams()
u = beam_directions(polar_deg, longitude_deg)
S = source_positions(u)
iso = config.ISOCENTER_mm

# Beam A01 (84 deg ring, longitude 273.75 deg)
u0, S0 = u[0], S[0]
# Orthogonal unit vector to u0
perp = np.cross(u0, [0.0, 1.0, 0.0])
perp = perp / np.linalg.norm(perp)

cases = [
    ("Isocenter (on axis)", iso, 0.0),
    ("Source position (on axis)", S0, 0.0),
    ("10 mm orthogonal offset", iso + 10.0 * perp, 10.0),
    ("15 mm orthogonal offset (RDF=0.5)", iso + 15.0 * perp, 15.0),
    ("Oblique point (+20 along u, +10 perp)", iso + 20.0 * u0 + 10.0 * perp, 10.0),
]

lines = ["Task 8: radial distance from beam A01 (84 deg ring, longitude 273.75 deg)", ""]
lines.append(f"Beam A01 unit direction u = {np.round(u0, 6).tolist()}")
lines.append("")
for label, pt, expected in cases:
    r = float(radial_distance_from_beam(pt, S0, u0))
    lines.append(f"  {label:<40s} expected = {expected:6.3f} mm   computed = {r:6.3f} mm")

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task8_radial_distance.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))