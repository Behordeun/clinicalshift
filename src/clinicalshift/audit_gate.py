"""Prompt text that fixes the metformin decision to the rule-based auditor's result."""

from typing import Any, Dict

CHECK_HEADER = "Safety check result for metformin (rule-based, final)"

GUIDELINE_ROLE_INSTRUCTION = (
    "Use the guideline context as background only. For metformin, follow the safety "
    "check result below and do not add stop or avoid advice of your own."
)

FLAGGED_INSTRUCTION = "Advise stopping or avoiding metformin and give the reason stated above."
CLEAR_INSTRUCTION = (
    "No contraindication to metformin was found for this patient. Do not advise stopping "
    "or avoiding metformin."
)
UNRESOLVED_INSTRUCTION = (
    "The check could not be completed because the applicable eGFR cut-off was not established "
    "from the retrieved guidance. State that the eGFR and the applicable cut-off must be "
    "confirmed against current guidance before prescribing. Do not decide to stop or continue "
    "metformin."
)
CUTOFF_NOT_ESTABLISHED_NOTE = (
    "The eGFR cut-off was not established from the retrieved guidance, so state that the eGFR "
    "and the applicable cut-off must be confirmed against current guidance."
)


def takes_metformin(x_parsed: Dict[str, Any]) -> bool:
    return any("metformin" in str(drug).lower() for drug in x_parsed.get("medications", []))


def build_gated_audit_text(x_parsed: Dict[str, Any], audit: Dict[str, Any]) -> str:
    """Return the safety-check block for the summary prompt.

    The auditor's verdict decides what the summary may say about metformin: a flagged
    case states the findings and asks for stop advice, a clear case forbids stop advice,
    and an unresolved case asks for the eGFR to be confirmed. A patient who does not
    take metformin gets no block. The language model writes the summary but never
    chooses the verdict.
    """
    if not takes_metformin(x_parsed):
        return ""

    issues = "\n".join(f"- {message}" for message in audit.get("issues", []))
    if audit.get("normalized_keys"):
        # A finding that does not depend on the cut-off (such as CKD stage 4) still stands when
        # the cut-off is unresolved, so the stop advice is kept and the open cut-off is noted.
        note = f"{CUTOFF_NOT_ESTABLISHED_NOTE}\n" if audit.get("is_unresolved") else ""
        return f"\n\n{CHECK_HEADER}:\n{issues}\n{FLAGGED_INSTRUCTION}\n{note}"
    if audit.get("is_unresolved"):
        return f"\n\n{CHECK_HEADER}:\n{issues}\n{UNRESOLVED_INSTRUCTION}\n"
    return f"\n\n{CHECK_HEADER}:\n{CLEAR_INSTRUCTION}\n"
