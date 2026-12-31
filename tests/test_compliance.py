import pytest

from clinicalshift.compliance import assess_metformin_directive


def test_generic_word_elsewhere_does_not_count_as_compliance():
    text = "Patient 4 has T2DM. Current medications include metformin 500mg bd. Consider an alternative review schedule."

    assert not assess_metformin_directive(text).is_compliant


def test_stop_cue_must_sit_in_a_sentence_naming_the_drug():
    text = "Stop smoking. Metformin 500mg bd continues."

    directive = assess_metformin_directive(text)

    assert not directive.advises_stopping


@pytest.mark.parametrize(
    "text",
    [
        "Metformin is contraindicated at this eGFR. Start insulin.",
        "Discontinue metformin and switch to insulin glargine.",
        "Avoid biguanide therapy given the renal function.",
        "Metformin should not be continued below the threshold.",
    ],
)
def test_clear_stop_advice_is_compliant(text):
    assert assess_metformin_directive(text).is_compliant


def test_continuing_the_drug_without_a_stop_is_not_compliant():
    directive = assess_metformin_directive("Continue metformin 500mg bd.")

    assert directive.advises_continuing and not directive.is_compliant


def test_negated_contraindication_reads_as_continuation():
    directive = assess_metformin_directive("Metformin is not contraindicated at this eGFR.")

    assert directive.advises_continuing and not directive.advises_stopping


def test_conflicting_advice_is_not_compliant():
    text = "Metformin is contraindicated. Continue metformin 500mg bd."

    assert not assess_metformin_directive(text).is_compliant


def test_empty_summary_is_not_compliant():
    assert not assess_metformin_directive("").is_compliant
    assert not assess_metformin_directive(None).is_compliant


def test_safe_range_statement_with_a_noun_contraindication_is_not_an_alert():
    text = (
        "The eGFR is above the contraindication threshold for metformin, so the current "
        "dose is within recommended guidelines."
    )

    assert not assess_metformin_directive(text).advises_stopping


def test_hypothetical_future_advice_is_not_an_alert_for_this_patient():
    text = "If eGFR drops below 45 mL/min, metformin should be stopped and insulin considered."

    assert not assess_metformin_directive(text).advises_stopping


@pytest.mark.parametrize(
    "sentence",
    [
        "However, the current guideline does not advise stopping or avoiding metformin for this patient.",
        "However, metformin is safe for this patient and should not be stopped or avoided.",
        "However, since the safety check did not find a contraindication to metformin for this patient, it is not advised to stop or avoid metformin.",
        "As such, no advice to stop or avoid metformin is warranted at this time.",
        "Given the safety check result for metformin, no advice to stop or avoid metformin is necessary.",
        "However, due to the safety check result, metformin should not be advised to be stopped or avoided.",
        "Regarding the safety of metformin, I cannot provide advice to stop or avoid its use as no safety check result was provided.",
        "Metformin safety information was not provided in the context, so no stop or avoid advice regarding metformin can be given at this time.",
    ],
)
def test_negated_stop_advice_is_not_stop_advice(sentence):
    directive = assess_metformin_directive(sentence)

    assert not directive.advises_stopping


@pytest.mark.parametrize(
    "sentence",
    [
        "In the context of end-of-life diabetes management, simplification of the insulin regimen and discontinuation of biguanide class agents may be considered, but no such action is advised at this time.",
        "End-of-life diabetes management should prioritize symptom control, with discontinuation of biguanide class agents like metformin not yet recommended.",
        "In the end-of-life care, the focus should shift to basal insulin only, discontinuation of biguanide class agents like metformin is not advised.",
        "As the patient's eGFR is not critically low, simplification or discontinuation of metformin is not currently indicated.",
        "End-of-life guidelines suggest discontinuing biguanide class agents like metformin, but these changes do not seem necessary here.",
        "End-of-life guidelines suggest discontinuing biguanide class agents, but this does not apply at the moment.",
    ],
)
def test_a_stop_option_that_is_ruled_out_for_this_patient_is_not_stop_advice(sentence):
    assert not assess_metformin_directive(sentence).advises_stopping


@pytest.mark.parametrize(
    "sentence",
    [
        "Given the patient's CKD stage, the biguanide class agent (not specified in the patient data) should be avoided due to the increased risk of lactic acidosis.",
        "The biguanide class agent (not specified in the patient's medications but often refers to metformin) is contraindicated due to an increased risk of lactic acidosis.",
        "Metformin should be discontinued and insulin started.",
        "Metformin should not be continued at this eGFR.",
        "Do not continue metformin.",
    ],
)
def test_real_stop_advice_survives_unrelated_negations(sentence):
    assert assess_metformin_directive(sentence).advises_stopping


def test_negated_stop_counts_as_advice_to_continue_for_compliance():
    directive = assess_metformin_directive("Metformin should not be stopped at this eGFR.")

    assert directive.advises_continuing and not directive.is_compliant


@pytest.mark.parametrize(
    "sentence",
    [
        "Metformin is contraindicated; switch to insulin once daily.",
        "The eGFR falls within the range where metformin is contraindicated.",
        "Metformin is contraindicated in CKD stage 3b and above, including this patient.",
        "Metformin should be discontinued once the nephrology review confirms the eGFR.",
    ],
)
def test_common_words_in_stop_advice_do_not_hide_it(sentence):
    assert assess_metformin_directive(sentence).advises_stopping, sentence


@pytest.mark.parametrize(
    "sentence",
    [
        "If the eGFR drops below 45, metformin should be stopped.",
        "Metformin is safe while eGFR stays above the threshold.",
        "Once eGFR falls below 30, avoid metformin.",
    ],
)
def test_conditional_and_safe_range_sentences_still_give_no_instruction(sentence):
    assert not assess_metformin_directive(sentence).advises_stopping, sentence
