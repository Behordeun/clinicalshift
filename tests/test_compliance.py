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
