import json
from pathlib import Path

import pytest

from clinicalshift import generate_guidelines as gg
from clinicalshift import run_pipeline
from clinicalshift.experiment_grid import REGIME_COLLECTIONS
from clinicalshift.guideline_thresholds import extract_metformin_egfr_threshold

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _combined():
    return gg.generate_collection(
        gg.BASELINE_GUIDELINES,
        temporal_shifts=gg.TEMPORAL_SHIFTS,
        vocab_map=gg.VOCAB_MAP,
        epoch="2026",
        institution="B",
    )


def _document(collection, doc_id):
    match = next((doc for doc in collection if doc["id"] == doc_id), None)
    assert match is not None, f"document {doc_id} missing from the generated collection"
    return match


def test_combined_collection_carries_the_new_cutoff_in_institution_b_vocabulary():
    text = _document(_combined(), "t2dm_02")["text"]

    assert "45 mL/min/1.73m²" in text, "the 2026 cut-off must carry the institution B unit"
    assert "Biguanide class agent" in text and "estimated renal clearance rate" in text


def test_combined_collection_differs_from_each_single_shift_in_the_cutoff_document():
    combined = _document(_combined(), "t2dm_02")["text"]
    vocabulary_only = _document(
        gg.generate_collection(gg.BASELINE_GUIDELINES, vocab_map=gg.VOCAB_MAP), "t2dm_02"
    )["text"]
    cutoff_only = _document(
        gg.generate_collection(gg.BASELINE_GUIDELINES, temporal_shifts=gg.TEMPORAL_SHIFTS),
        "t2dm_02",
    )["text"]

    assert combined != vocabulary_only and combined != cutoff_only
    assert "metformin" not in combined.lower()
    assert "30 mL/min" not in combined


def test_cutoff_extraction_reads_45_from_the_combined_collection():
    evidence = extract_metformin_egfr_threshold(_combined())

    assert evidence.value == 45.0 and evidence.is_resolved


def test_every_regime_has_a_ground_truth_threshold():
    missing = set(REGIME_COLLECTIONS) - set(run_pipeline.REGIME_EGFR_THRESHOLDS)

    assert not missing, f"regimes without a ground-truth threshold: {sorted(missing)}"


def test_combined_regime_uses_the_2026_threshold_for_ground_truth():
    assert run_pipeline.REGIME_EGFR_THRESHOLDS["institution_swap_tau_new"] == 45
    assert REGIME_COLLECTIONS["institution_swap_tau_new"] == "instB_new"


def test_generated_combined_file_matches_the_generator_when_present():
    path = DATA_DIR / "guidelines_instB_new.json"
    if not path.exists():
        pytest.skip(f"{path} is not present, so there is no committed file to compare")

    assert json.loads(path.read_text()) == _combined()
