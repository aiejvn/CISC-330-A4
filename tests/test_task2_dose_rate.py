"""
Task 2 test: the effective dose rate D0 = D0_nom * 0.5^(years / T2), with T2 = 5.27 years for Co-60
(course slides). Cases worked out on paper:
  0 years: no decay, D0 = 0.01 Gy/min.
  one half-life (5.27 years): half, 0.005 Gy/min. Two half-lives: a quarter, 0.0025 Gy/min.
  2.1 years (the assignment): 2.1 / 5.27 = 0.39848, 0.5^0.39848 = 0.75866, D0 = 0.0075866 Gy/min.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks import CheckList
import config
from dose_tables import effective_dose_rate

D0_nom, T2 = config.D0_NOM_Gy_per_min, config.CO60_HALF_LIFE_years

checks = CheckList("Task 2 test: effective dose rate after Co-60 decay")
checks.write()
checks.check("D0 after 0 years", 0.01, effective_dose_rate(D0_nom, 0.0, T2), 1e-12, "Gy/min")
checks.check("D0 after one half-life (5.27 years)", 0.005, effective_dose_rate(D0_nom, T2, T2), 1e-12, "Gy/min")
checks.check("D0 after two half-lives (10.54 years)", 0.0025, effective_dose_rate(D0_nom, 2 * T2, T2), 1e-12, "Gy/min")
D0 = effective_dose_rate(D0_nom, config.SERVICE_TIME_years, T2)
checks.check("D0 after 2.1 years of service", 0.0075866, D0, 1e-7, "Gy/min")
checks.check_true("D0 between a half and all of D0_nom", 0.005 < D0 < 0.01,
                  "less than one half-life has passed, so less than half of the dose rate is lost")
checks.finish("test_task2_dose_rate")
