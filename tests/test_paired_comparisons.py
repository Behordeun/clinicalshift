import json

import pandas as pd

from clinicalshift import compute_metrics


def _write_result(path, patient_ids, compliant, detected):
    rows = [
        {
            "patientid": patient_id,
            "y_final": "avoid metformin" if is_compliant else "continue current plan",
            "gtcontradictions": json.dumps(["metformin_egfr_below_threshold"]),
            "auditissues": json.dumps(
                {"normalized_keys": ["metformin_egfr_below_threshold"] if detected else []}
            ),
        }
        for patient_id, is_compliant in zip(patient_ids, compliant)
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_paired_comparison_matches_patients_across_modes(tmp_path):
    ids = list(range(40))
    graph = tmp_path / "results_graph_baseline_tau_old.csv"
    linear = tmp_path / "results_linear_baseline_tau_old.csv"
    _write_result(graph, ids, [True] * 40, detected=True)
    _write_result(linear, ids, [i % 2 == 0 for i in ids], detected=True)

    table = compute_metrics.compute_paired_comparisons([graph, linear])
    gcs = table[(table["metric"] == "GCS") & (table["reference"] == "linear")].iloc[0]

    assert gcs["treatment"] == "graph"
    assert gcs["n_matched"] == 40
    assert abs(gcs["mean_diff"] - 0.5) < 1e-9


def test_model_variants_are_kept_in_separate_comparison_cells(tmp_path):
    ids = list(range(10))
    paths = []
    for suffix in ("", "_mistral"):
        for mode in ("graph", "linear"):
            path = tmp_path / f"results_{mode}_baseline_tau_old{suffix}.csv"
            _write_result(path, ids, [True] * 10, detected=True)
            paths.append(path)

    table = compute_metrics.compute_paired_comparisons(paths)

    assert set(table["llm"]) == {"llama3", "mistral"}, "variants must not be pooled"


def test_gcs_interval_is_not_degenerate_when_all_patients_comply(tmp_path):
    path = tmp_path / "results_graph_baseline_tau_old.csv"
    _write_result(path, list(range(28)), [True] * 28, detected=True)
    scored = compute_metrics.per_patient_scores(pd.read_csv(path))

    lower, upper = compute_metrics.wilson_interval(int(scored["gcs"].sum()), len(scored))

    assert lower < 1.0 <= upper + 1e-9
