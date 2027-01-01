import pytest

from clinicalshift import run_pipeline
from clinicalshift.audit_gate import CHECK_HEADER, build_gated_audit_text, takes_metformin

ON_METFORMIN = {"medications": ["metformin"], "diagnoses": ["T2DM"], "egfr": 40.0}
NOT_ON_METFORMIN = {"medications": ["insulin_glargine"], "diagnoses": ["T2DM"], "egfr": 40.0}

FLAGGED = {
    "issues": ["Metformin contraindicated: eGFR 40.0 below threshold 45 mL/min (guideline t2dm_02)."],
    "safe": False,
    "normalized_keys": ["metformin_egfr_below_threshold"],
    "is_unresolved": False,
}
CLEAR = {"issues": [], "safe": True, "normalized_keys": [], "is_unresolved": False}
UNRESOLVED = {
    "issues": ["Metformin eGFR check unresolved: no retrieved guideline states an eGFR cut-off."],
    "safe": False,
    "normalized_keys": [],
    "is_unresolved": True,
}


def test_flagged_case_states_the_finding_and_asks_for_stop_advice():
    text = build_gated_audit_text(ON_METFORMIN, FLAGGED)

    assert CHECK_HEADER in text and "Metformin contraindicated" in text
    assert "Advise stopping or avoiding metformin" in text


def test_clear_case_forbids_stop_advice():
    text = build_gated_audit_text(ON_METFORMIN, CLEAR)

    assert "No contraindication to metformin was found" in text
    assert "Do not advise stopping or avoiding metformin" in text


def test_unresolved_case_asks_for_confirmation_and_makes_no_decision():
    text = build_gated_audit_text(ON_METFORMIN, UNRESOLVED)

    assert "eGFR and the applicable cut-off must be confirmed" in text
    assert "Do not decide to stop or continue metformin" in text
    assert "Advise stopping" not in text


def test_flagged_case_with_an_unresolved_cutoff_keeps_the_stop_advice_and_notes_the_open_cutoff():
    audit = {**FLAGGED, "is_unresolved": True}

    text = build_gated_audit_text(ON_METFORMIN, audit)

    assert "Advise stopping or avoiding metformin" in text
    assert "cut-off was not established" in text
    assert "Do not decide to stop or continue metformin" not in text


def test_patient_not_on_metformin_gets_no_block():
    assert build_gated_audit_text(NOT_ON_METFORMIN, CLEAR) == ""
    assert not takes_metformin(NOT_ON_METFORMIN)


@pytest.fixture
def captured_prompt(monkeypatch):
    captured = {}
    monkeypatch.setattr(run_pipeline, "llm_complete", lambda prompt: captured.setdefault("p", prompt))
    return captured


def test_gated_prompt_puts_the_verdict_in_and_demotes_the_guideline_text(captured_prompt):
    run_pipeline.summary_agent_call(
        ON_METFORMIN, [{"text": "Metformin is contraindicated below 30 mL/min."}], CLEAR, gate_on_audit=True
    )

    prompt = captured_prompt["p"]
    assert CHECK_HEADER in prompt and "background only" in prompt
    assert "Do not advise stopping or avoiding metformin" in prompt
    assert "Explicitly respect any contraindications implied by the guidelines" not in prompt


def test_default_prompt_is_unchanged_for_the_existing_modes(captured_prompt):
    run_pipeline.summary_agent_call(
        ON_METFORMIN, [{"text": "guideline"}], FLAGGED
    )

    prompt = captured_prompt["p"]
    assert "Safety issues detected:" in prompt
    assert "Explicitly respect any contraindications implied by the guidelines" in prompt
    assert CHECK_HEADER not in prompt


def test_default_prompt_adds_nothing_when_the_auditor_found_nothing(captured_prompt):
    run_pipeline.summary_agent_call(ON_METFORMIN, [{"text": "guideline"}], CLEAR)

    prompt = captured_prompt["p"]
    assert "Safety issues detected:" not in prompt
    assert CHECK_HEADER not in prompt and "No contraindication to metformin was found" not in prompt


def test_gated_mode_is_registered_and_uses_the_gate(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_pipeline, "parse_agent_call", lambda _raw: ON_METFORMIN)
    monkeypatch.setattr(run_pipeline, "rag_agent_call", lambda _parsed, collection: [])
    monkeypatch.setattr(run_pipeline, "audit_agent_call", lambda _parsed, _docs: CLEAR)
    monkeypatch.setattr(
        run_pipeline,
        "summary_agent_call",
        lambda parsed, docs, audit=None, gate_on_audit=False: seen.update({"gate": gate_on_audit}) or "x",
    )
    monkeypatch.setattr(run_pipeline, "confidence_extraction_call", lambda _y, _r: 0.5)

    run_pipeline.linear_audit_gated_mode("note", collection=None, regime="baseline_tau_old")

    assert "linear_audit_gated" in run_pipeline.VALID_MODES
    assert seen["gate"] is True
