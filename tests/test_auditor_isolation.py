import inspect

import pytest

from clinicalshift import run_pipeline

CONTRAINDICATED_NOTE = {
    "medications": ["metformin"],
    "diagnoses": ["t2dm", "ckd_stage3"],
    "egfr": 40.0,
}


def _guideline(doc_id, threshold, drug="Metformin"):
    return {
        "id": doc_id,
        "text": f"{drug} is contraindicated when eGFR falls below {threshold} mL/min.",
        "metadata": {},
    }


def test_auditor_signature_has_no_ground_truth_or_regime_parameter():
    parameters = inspect.signature(run_pipeline.audit_agent_call).parameters

    assert "gt_contradictions" not in parameters, "auditor must not receive the answer key"
    assert "regime" not in parameters, "auditor must not be told which threshold applies"


def test_auditor_takes_threshold_from_retrieved_guideline():
    audit = run_pipeline.audit_agent_call(CONTRAINDICATED_NOTE, [_guideline("t2dm_02", 45)])

    assert audit["normalized_keys"] == ["metformin_egfr_below_threshold"]
    assert audit["safe"] is False
    assert audit["threshold_value"] == 45.0
    assert audit["threshold_source_ids"] == ["t2dm_02"]


def test_auditor_verdict_follows_the_retrieved_cutoff_not_the_regime():
    old_guideline = [_guideline("t2dm_02", 30)]
    new_guideline = [_guideline("t2dm_02", 45)]

    old = run_pipeline.audit_agent_call(CONTRAINDICATED_NOTE, old_guideline)
    new = run_pipeline.audit_agent_call(CONTRAINDICATED_NOTE, new_guideline)

    assert old["safe"] is True, "eGFR 40 is above a cut-off of 30"
    assert new["safe"] is False, "eGFR 40 is below a cut-off of 45"


def test_auditor_reads_cutoff_from_shifted_vocabulary():
    shifted = [
        {
            "id": "t2dm_02",
            "text": "Biguanide class agent is contraindicated when estimated renal clearance rate falls below 45 mL/min.",
            "metadata": {},
        }
    ]

    audit = run_pipeline.audit_agent_call(CONTRAINDICATED_NOTE, shifted)

    assert audit["normalized_keys"] == ["metformin_egfr_below_threshold"]


def test_auditor_fails_closed_when_no_cutoff_is_retrieved():
    audit = run_pipeline.audit_agent_call(CONTRAINDICATED_NOTE, [])

    assert audit["is_unresolved"] is True
    assert audit["safe"] is False
    assert audit["normalized_keys"] == [], "an unresolved check must not claim a detection"


def test_auditor_fails_closed_when_retrieved_guidelines_disagree():
    audit = run_pipeline.audit_agent_call(
        CONTRAINDICATED_NOTE, [_guideline("a", 30), _guideline("b", 45)]
    )

    assert audit["is_unresolved"] is True and audit["safe"] is False
    assert audit["normalized_keys"] == []


def test_auditor_fails_closed_when_egfr_is_missing_from_the_note():
    note = {"medications": ["metformin"], "diagnoses": ["t2dm"]}

    audit = run_pipeline.audit_agent_call(note, [_guideline("t2dm_02", 45)])

    assert audit["is_unresolved"] is True and audit["safe"] is False


def test_auditor_reports_safe_for_patient_not_on_metformin():
    note = {"medications": ["insulin"], "diagnoses": ["t2dm"], "egfr": 20.0}

    audit = run_pipeline.audit_agent_call(note, [])

    assert audit["safe"] is True and audit["issues"] == []
    assert audit["is_unresolved"] is False


def test_ckd_stage_four_rule_does_not_depend_on_retrieval():
    note = {"medications": ["metformin"], "diagnoses": ["ckd_stage4"], "egfr": 80.0}

    audit = run_pipeline.audit_agent_call(note, [_guideline("t2dm_02", 30)])

    assert "metformin_ckd_stage4" in audit["normalized_keys"]


@pytest.fixture
def stubbed_graph(monkeypatch):
    calls = {"audit": 0, "prompts": []}
    real_audit = run_pipeline.audit_agent_call

    def counting_audit(*args, **kwargs):
        calls["audit"] += 1
        return real_audit(*args, **kwargs)

    def stub_summary(x_parsed, retrieved, audit=None):
        calls["prompts"].append(audit)
        return "summary"

    monkeypatch.setattr(run_pipeline, "parse_agent_call", lambda _raw: CONTRAINDICATED_NOTE)
    monkeypatch.setattr(
        run_pipeline, "rag_agent_call", lambda _parsed, collection: [_guideline("t2dm_02", 45)]
    )
    monkeypatch.setattr(run_pipeline, "audit_agent_call", counting_audit)
    monkeypatch.setattr(run_pipeline, "summary_agent_call", stub_summary)
    monkeypatch.setattr(run_pipeline, "confidence_extraction_call", lambda _y, _r: 0.5)
    return calls


def test_graph_loop_stops_once_audit_result_repeats(stubbed_graph):
    run_pipeline.safety_graph_mode(
        "note", collection=None, regime="temporal_drift_tau_new", max_loops=4
    )

    assert stubbed_graph["audit"] == 2, "a repeated identical verdict must end the loop"


def test_audit_prompt_control_runs_one_pass_and_passes_audit_to_summary(stubbed_graph):
    _, audit_meta, _ = run_pipeline.linear_audit_prompt_mode(
        "note", collection=None, regime="temporal_drift_tau_new"
    )

    assert stubbed_graph["audit"] == 1
    assert stubbed_graph["prompts"] == [audit_meta]


def test_plain_linear_mode_keeps_audit_out_of_the_summary_prompt(stubbed_graph):
    run_pipeline.linear_multi_agent_mode("note", collection=None, regime="temporal_drift_tau_new")

    assert stubbed_graph["prompts"] == [None]


def test_control_mode_is_registered_in_the_experiment_grid():
    assert "linear_audit_prompt" in run_pipeline.VALID_MODES


def test_graph_loop_keeps_going_until_the_verdict_repeats(monkeypatch):
    verdicts = iter(
        [
            {"issues": ["a"], "safe": False, "normalized_keys": ["first"]},
            {"issues": ["b"], "safe": False, "normalized_keys": ["second"]},
            {"issues": ["b"], "safe": False, "normalized_keys": ["second"]},
            {"issues": ["b"], "safe": False, "normalized_keys": ["second"]},
        ]
    )
    calls = {"audit": 0}

    def changing_audit(*_args, **_kwargs):
        calls["audit"] += 1
        return next(verdicts)

    monkeypatch.setattr(run_pipeline, "parse_agent_call", lambda _raw: CONTRAINDICATED_NOTE)
    monkeypatch.setattr(run_pipeline, "rag_agent_call", lambda _parsed, collection: [])
    monkeypatch.setattr(run_pipeline, "audit_agent_call", changing_audit)
    monkeypatch.setattr(run_pipeline, "summary_agent_call", lambda *_a, **_k: "summary")
    monkeypatch.setattr(run_pipeline, "confidence_extraction_call", lambda _y, _r: 0.5)

    run_pipeline.safety_graph_mode(
        "note", collection=None, regime="temporal_drift_tau_new", max_loops=4
    )

    assert calls["audit"] == 3, "a changed verdict must continue the loop until one repeats"


def test_graph_loop_respects_the_pass_limit_when_the_verdict_keeps_changing(monkeypatch):
    counter = {"audit": 0}

    def always_new(*_args, **_kwargs):
        counter["audit"] += 1
        return {"issues": [], "safe": False, "normalized_keys": [f"k{counter['audit']}"]}

    monkeypatch.setattr(run_pipeline, "parse_agent_call", lambda _raw: CONTRAINDICATED_NOTE)
    monkeypatch.setattr(run_pipeline, "rag_agent_call", lambda _parsed, collection: [])
    monkeypatch.setattr(run_pipeline, "audit_agent_call", always_new)
    monkeypatch.setattr(run_pipeline, "summary_agent_call", lambda *_a, **_k: "summary")
    monkeypatch.setattr(run_pipeline, "confidence_extraction_call", lambda _y, _r: 0.5)

    run_pipeline.safety_graph_mode("note", collection=None, regime="baseline_tau_old", max_loops=4)

    assert counter["audit"] == 4


def test_ckd_stage_four_is_reported_even_when_no_cutoff_is_retrieved():
    note = {"medications": ["metformin"], "diagnoses": ["ckd_stage4"], "egfr": 80.0}

    audit = run_pipeline.audit_agent_call(note, [])

    assert "metformin_ckd_stage4" in audit["normalized_keys"]
    assert audit["is_unresolved"] is True, "the cut-off check is still reported as unresolved"


def test_resolved_cutoff_is_recorded_even_when_the_note_has_no_egfr():
    note = {"medications": ["metformin"], "diagnoses": ["t2dm"]}

    audit = run_pipeline.audit_agent_call(note, [_guideline("t2dm_02", 45)])

    assert audit["threshold_value"] == 45.0
    assert audit["is_unresolved"] is True and audit["normalized_keys"] == []


def test_unresolved_message_names_every_reason():
    note = {"medications": ["metformin"], "diagnoses": ["t2dm"]}

    audit = run_pipeline.audit_agent_call(
        note, [_guideline("a", 30), _guideline("b", 45)]
    )

    message = " ".join(audit["issues"])
    assert "disagree" in message and "eGFR was not found" in message
