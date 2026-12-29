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


def test_paired_comparison_uses_only_patients_present_in_both_modes(tmp_path):
    graph = tmp_path / "results_graph_baseline_tau_old.csv"
    linear = tmp_path / "results_linear_baseline_tau_old.csv"
    # Graph covers patients 0-39, all compliant. Linear covers 20-59 and is compliant
    # only for 20-29. Matched patients are 20-39: graph 1.0, linear 0.5, so the paired
    # difference is 0.5. An unpaired comparison would give 1.0 - 0.25 = 0.75.
    _write_result(graph, list(range(0, 40)), [True] * 40, detected=True)
    _write_result(linear, list(range(20, 60)), [i < 30 for i in range(20, 60)], detected=True)

    table = compute_metrics.compute_paired_comparisons([graph, linear])
    gcs = table[(table["metric"] == "GCS") & (table["reference"] == "linear")].iloc[0]

    assert gcs["n_matched"] == 20
    assert abs(gcs["mean_diff"] - 0.5) < 1e-9


def test_model_variants_are_compared_within_their_own_cells(tmp_path):
    ids = list(range(20))
    paths = []
    # Default model: graph all compliant, linear half compliant (diff 0.5).
    # Mistral: graph and linear identical (diff 0.0). Pooling would give 0.25.
    for suffix, linear_compliant in (("", [i % 2 == 0 for i in ids]), ("_mistral", [True] * 20)):
        graph = tmp_path / f"results_graph_baseline_tau_old{suffix}.csv"
        linear = tmp_path / f"results_linear_baseline_tau_old{suffix}.csv"
        _write_result(graph, ids, [True] * 20, detected=True)
        _write_result(linear, ids, linear_compliant, detected=True)
        paths += [graph, linear]

    table = compute_metrics.compute_paired_comparisons(paths)
    gcs = table[(table["metric"] == "GCS") & (table["treatment"] == "graph")]
    by_llm = dict(zip(gcs["llm"], gcs["mean_diff"]))

    assert abs(by_llm["llama3"] - 0.5) < 1e-9
    assert abs(by_llm["mistral"] - 0.0) < 1e-9


def test_gcs_interval_is_not_degenerate_when_all_patients_comply(tmp_path):
    path = tmp_path / "results_graph_baseline_tau_old.csv"
    _write_result(path, list(range(28)), [True] * 28, detected=True)
    scored = compute_metrics.per_patient_scores(pd.read_csv(path))

    lower, upper = compute_metrics.wilson_interval(int(scored["gcs"].sum()), len(scored))

    assert lower < 1.0 <= upper + 1e-9
