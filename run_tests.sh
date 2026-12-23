#!/bin/bash
# Runs all tests and the Task 1 to 7, 13 and 14 outputs (about two minutes):   bash run_tests.sh
# AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1      # keeps __pycache__ folders out of the code folder
status=0
for script in tests/test_utilities.py tests/test_task1_transform.py tests/test_task2_dose_rate.py \
              tests/test_task3_daf.py tests/test_task4_rdf.py tests/test_task5_beams.py \
              tests/test_task6_skin_entry.py tests/test_task7_beam_safety.py \
              run_task1_transform.py run_task2_dose_rate.py run_task3_daf_table.py run_task4_rdf_table.py \
              run_task5_beam_directions.py run_task6_skin_entry.py run_task7_beam_safety.py \
              run_task13_visualizations.py run_task14_forward_planning.py; do
    echo "=== $script"
    python3 "$script" || status=1
done
exit $status
