"""
run_task2_dose_rate.py - Task 2: the dose rate of one beam at the time of treatment.
Saves outputs/task2_dose_rate.txt.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import config
from dose_tables import effective_dose_rate

D0_nom, years, T2 = config.D0_NOM_Gy_per_min, config.SERVICE_TIME_years, config.CO60_HALF_LIFE_years
D0 = effective_dose_rate(D0_nom, years, T2)
lines = ["Task 2: effective dose rate at the time of treatment",
         "",
         f"D0 = D0_nom x 0.5^(t / T2) = {D0_nom} Gy/min x 0.5^({years} / {T2})",
         f"   = {D0_nom} Gy/min x {0.5 ** (years / T2):.5f} = {D0:.7f} Gy/min in the center of one pencil beam",
         f"   = {100 * D0 / D0_nom:.1f}% of the nominal dose rate"]
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
with open(os.path.join(config.OUTPUT_DIR, "task2_dose_rate.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
