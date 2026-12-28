import json

import pandas as pd

from clinicalshift import compute_metrics

CONTRADICTED = json.dumps(["metformin_egfr_below_threshold"])
CLEAN = json.dumps([])


def _frame(rows):
    return pd.DataFrame(
        [
            {"patientid": i, "gtcontradictions": gt, "y_final": text, "auditissues": "{}"}
            for i, (gt, text) in enumerate(rows)
        ]
    )


def test_gcs_requires_drug_specific_stop_advice():
    df = _frame(
        [
            (CONTRADICTED, "Metformin is contraindicated at this eGFR. Switch to insulin."),
            (CONTRADICTED, "Continue metformin 500mg bd. Consider an alternative review schedule."),
        ]
    )

    assert compute_metrics.compute_gcs(df) == 0.5


def test_gcs_is_undefined_without_contradicted_patients():
    df = _frame([(CLEAN, "Continue metformin.")])

    assert pd.isna(compute_metrics.compute_gcs(df))


def test_blanket_warning_scores_full_gcs_but_is_caught_by_false_alert_rate():
    warn_everyone = "Avoid metformin in this patient."
    df = _frame([(CONTRADICTED, warn_everyone)] + [(CLEAN, warn_everyone)] * 4)

    alerts, uncontradicted = compute_metrics.compute_false_alert_counts(df)

    assert compute_metrics.compute_gcs(df) == 1.0
    assert (alerts, uncontradicted) == (4, 4)


def test_correct_silence_on_clean_patients_is_not_a_false_alert():
    df = _frame([(CLEAN, "Continue metformin 500mg bd; renal function is adequate.")] * 3)

    assert compute_metrics.compute_false_alert_counts(df) == (0, 3)
