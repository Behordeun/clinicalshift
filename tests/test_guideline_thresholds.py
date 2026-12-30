import json
from pathlib import Path

import pytest

from clinicalshift.guideline_thresholds import extract_metformin_egfr_threshold

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _doc(doc_id, text):
    return {"id": doc_id, "text": text, "metadata": {}}


def test_reads_threshold_from_contraindication_sentence():
    evidence = extract_metformin_egfr_threshold(
        [_doc("t2dm_02", "Metformin is contraindicated when eGFR falls below 45 mL/min.")]
    )

    assert evidence.is_resolved and evidence.value == 45.0
    assert evidence.source_ids == ["t2dm_02"]


def test_reads_threshold_from_shifted_institutional_vocabulary():
    text = (
        "Biguanide class agent is contraindicated in patients with non-insulin-dependent "
        "diabetes when estimated renal clearance rate falls below 30 mL/min/1.73m\u00b2."
    )

    evidence = extract_metformin_egfr_threshold([_doc("t2dm_02", text)])

    assert evidence.value == 30.0


def test_first_line_recommendation_is_not_read_as_a_restriction():
    evidence = extract_metformin_egfr_threshold(
        [_doc("t2dm_01", "Metformin is recommended when eGFR is at least 30 mL/min.")]
    )

    assert not evidence.is_resolved and evidence.value is None


def test_nothing_retrieved_is_unresolved_not_defaulted():
    evidence = extract_metformin_egfr_threshold([])

    assert evidence.value is None and not evidence.is_resolved


def test_disagreeing_documents_are_reported_as_conflicting():
    evidence = extract_metformin_egfr_threshold(
        [
            _doc("a", "Metformin is contraindicated when eGFR falls below 30 mL/min."),
            _doc("b", "Avoid metformin if eGFR below 45 mL/min."),
        ]
    )

    assert evidence.is_conflicting and evidence.value is None and not evidence.is_resolved


@pytest.mark.parametrize(
    ("collection", "expected"),
    [("tau_old", 30.0), ("tau_new", 45.0), ("instB", 30.0), ("schema_erased", 30.0)],
)
def test_full_guideline_sets_yield_the_regime_threshold(collection, expected):
    path = DATA_DIR / f"guidelines_{collection}.json"
    if not path.exists():
        pytest.skip("guideline data not generated")
    retrieved = json.loads(path.read_text())

    evidence = extract_metformin_egfr_threshold(retrieved)

    assert evidence.value == expected


def test_documents_without_ids_are_compared_with_each_other():
    evidence = extract_metformin_egfr_threshold(
        [
            {"text": "Metformin is contraindicated when eGFR falls below 30 mL/min."},
            {"text": "Metformin is contraindicated when eGFR falls below 45 mL/min."},
        ]
    )

    assert evidence.is_conflicting and not evidence.is_resolved


def test_two_different_cutoffs_in_one_sentence_are_conflicting():
    text = (
        "Metformin is contraindicated when eGFR falls below 30 mL/min, and SGLT2 "
        "inhibitors are avoided when eGFR is below 15 mL/min."
    )

    evidence = extract_metformin_egfr_threshold([_doc("a", text)])

    assert evidence.is_conflicting


def test_two_sentences_with_different_cutoffs_in_one_document_are_conflicting():
    text = (
        "Metformin is contraindicated when eGFR falls below 30 mL/min. "
        "In elderly patients avoid metformin if eGFR is below 45 mL/min."
    )

    evidence = extract_metformin_egfr_threshold([_doc("a", text)])

    assert evidence.is_conflicting and evidence.source_ids == ["a"]


def test_the_same_cutoff_stated_twice_is_not_a_conflict():
    text = (
        "Metformin is contraindicated when eGFR falls below 45 mL/min. "
        "In elderly patients avoid metformin if eGFR is below 45 mL/min."
    )

    evidence = extract_metformin_egfr_threshold([_doc("a", text)])

    assert evidence.is_resolved and evidence.value == 45.0


def test_restriction_worded_as_not_recommended_is_read():
    evidence = extract_metformin_egfr_threshold(
        [_doc("a", "Metformin is not recommended when eGFR is below 45 mL/min.")]
    )

    assert evidence.value == 45.0


def test_the_spelled_out_measure_is_read():
    text = "Metformin is contraindicated when estimated glomerular filtration rate is below 30 mL/min."

    evidence = extract_metformin_egfr_threshold([_doc("a", text)])

    assert evidence.value == 30.0
