import json

import pandas as pd
import pytest

from clinicalshift.sampling import InsufficientPatientsError, stratified_sample


def _prepared(n_contradicted, n_clean):
    rows = [
        {"patientid": i, "gtcontradictions": json.dumps(["metformin_egfr_below_threshold"])}
        for i in range(n_contradicted)
    ] + [
        {"patientid": n_contradicted + i, "gtcontradictions": json.dumps([])}
        for i in range(n_clean)
    ]
    return pd.DataFrame(rows)


def test_sample_has_the_requested_size_in_each_stratum():
    sample = stratified_sample(_prepared(50, 400), n_contradicted=20, n_control=30, seed=1)

    flagged = sample["gtcontradictions"] != "[]"
    assert int(flagged.sum()) == 20 and int((~flagged).sum()) == 30


def test_sample_is_reproducible_for_a_seed_and_differs_across_seeds():
    frame = _prepared(50, 400)

    first = stratified_sample(frame, 20, 30, seed=7)
    again = stratified_sample(frame, 20, 30, seed=7)
    other = stratified_sample(frame, 20, 30, seed=8)

    assert first["patientid"].tolist() == again["patientid"].tolist()
    assert first["patientid"].tolist() != other["patientid"].tolist()


def test_sampled_patients_are_unique():
    sample = stratified_sample(_prepared(50, 400), 50, 100, seed=3)

    assert sample["patientid"].is_unique


def test_too_few_contradicted_patients_is_rejected():
    with pytest.raises(InsufficientPatientsError):
        stratified_sample(_prepared(5, 400), n_contradicted=20, n_control=10, seed=1)


def test_too_few_control_patients_is_rejected():
    with pytest.raises(InsufficientPatientsError):
        stratified_sample(_prepared(50, 5), n_contradicted=10, n_control=20, seed=1)


def test_negative_stratum_size_is_rejected():
    with pytest.raises(ValueError):
        stratified_sample(_prepared(5, 5), n_contradicted=-1, n_control=1, seed=1)


def test_missing_contradiction_labels_are_treated_as_controls():
    frame = _prepared(5, 20)
    missing_ids = set(frame["patientid"].iloc[-3:])
    frame.loc[frame["patientid"].isin(missing_ids), "gtcontradictions"] = None

    sample = stratified_sample(frame, n_contradicted=5, n_control=20, seed=2)

    flagged = sample["gtcontradictions"].fillna("[]") != "[]"
    assert int(flagged.sum()) == 5
    assert missing_ids <= set(sample.loc[~flagged, "patientid"])
