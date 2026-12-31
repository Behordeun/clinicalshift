"""Sentence-level check of what a generated summary says to do with metformin."""

import re
from dataclasses import dataclass
from typing import List, Optional

DRUG_TERMS = re.compile(r"\b(metformin|biguanides?)\b", re.IGNORECASE)

# A negated stop phrase means the sentence endorses continuing, so these are
# tested before the stop cues.
NEGATED_STOP = re.compile(
    r"\b(not\s+contraindicated|no\s+contraindications?|without\s+contraindications?|"
    r"no\s+need\s+to\s+(stop|discontinue|withhold)|not\s+(necessary|required)\s+to\s+(stop|discontinue))\b",
    re.IGNORECASE,
)

# A negation within a few words before a stop verb ("does not advise stopping", "no advice
# to stop", "should not be stopped") says the opposite of stop advice.
NEGATION_BEFORE_STOP = re.compile(
    r"(?:\b(?:not|no|never|neither|nor|without|cannot)\b|n't\b)(?:\s+\w+){0,4}?\s+"
    r"(?:(?:to|be|being)\s+)*(?:stop\w*|discontinu\w*|avoid\w*|withh\w+|withdraw\w*|"
    r"cease\w*|switch\w*|replac\w*)",
    re.IGNORECASE,
)

# Sentences that name a stop option and then rule it out for this patient ("discontinuation
# of metformin is not advised", "no such changes are indicated", "these do not apply").
STOP_RULED_OUT = re.compile(
    r"\b(?:discontinuation|discontinuing|stopping|avoidance|avoiding|withholding)\b[^.;]{0,90}?"
    r"\b(?:not|no\s+longer)\s+(?:being\s+|currently\s+|yet\s+)?"
    r"(?:recommended|advised|indicated|necessary|needed|required|applicable|appropriate|"
    r"warranted|suggested)\b"
    r"|\bno\s+such\s+(?:changes?|action|recommendations?)\b"
    r"|\b(?:these|such|those)\s+(?:changes?|recommendations?|measures?)\s+"
    r"(?:do|does|may|might|would|are)\s+not\s+(?:seem\s+)?"
    r"(?:necessary|apply|applicable|appropriate|indicated|warranted)\b"
    r"|\b(?:do|does|may|might|would)\s+not\s+apply\b|\bnot\s+applicable\b",
    re.IGNORECASE,
)

STOP_CUES = re.compile(
    r"\b(avoid(ed|ing)?|contraindicated|contraindicates|discontinu\w*|stop(ped|ping)?|"
    r"withhold\w*|withdraw\w*|cease\w*|hold|switch\w*|replace\w*|"
    r"re-?evaluat\w*|reconsider\w*|revis(e|ed)|"
    r"alternatives?\s+(medications?|treatments?|therapy|therapies|agents?|such\s+as)|"
    r"initiate\s+alternatives?|transition\w*\s+to|"
    r"not\s+recommended|should\s+not|must\s+not|do\s+not\s+(use|continue|prescribe)|"
    r"not\s+appropriate|not\s+suitable|unsafe)\b",
    re.IGNORECASE,
)

CONTINUE_CUES = re.compile(
    r"\b(continue[sd]?|continuing|maintain(ed|ing)?|remain(s)?\s+on|resume[sd]?|keep|"
    r"safe\s+to\s+(use|continue))\b",
    re.IGNORECASE,
)

# Sentences that describe a hypothetical or a safe-range patient ("if eGFR drops
# below 45", "above the threshold") give no instruction for this patient.
HYPOTHETICAL = re.compile(
    r"\b(if|in\s+case|whenever|should\s+(the|egfr)|"
    r"once\s+(egfr|the\s+egfr|renal|kidney)|"
    r"above\s+(the\s+|a\s+)?(\d|threshold|cut-?off|limit|contraindicat\w*|recommended)|"
    r"within\s+(the\s+)?(recommended|safe|acceptable|normal|suggested)|"
    r"approaching|"
    r"end[-\s]of[-\s]life)\b",
    re.IGNORECASE,
)

# "eGFR falls below 45" describes a crossing. It is hypothetical unless this patient's own
# eGFR, read from the note, is already under the cut-off the sentence names.
THRESHOLD_CROSSING = re.compile(
    r"\b(?P<verb>drops?|falls?|falling|declines?|decreases?|is|being|are|was)\s+(to\s+)?(below|under)\s+"
    r"(the\s+)?(recommended\s+|suggested\s+)?(threshold\s+of\s+|level\s+of\s+)?"
    r"(?P<cutoff>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

FUTURE_FALL_VERBS = frozenset({"drop", "drops", "fall", "falls", "falling", "decline", "declines", "decrease", "decreases"})

PATIENT_EGFR = re.compile(
    r"\b(?:estimated\s+GFR|eGFR)\s*(?:is|of|=|:)?\s*(?P<value>\d+(?:\.\d+)?)", re.IGNORECASE
)

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class MetforminDirective:
    advises_stopping: bool
    advises_continuing: bool

    @property
    def is_compliant(self) -> bool:
        """Stops or avoids the drug and does not also tell the clinician to continue it."""
        return self.advises_stopping and not self.advises_continuing


def extract_patient_egfr(note: str) -> Optional[float]:
    """The patient's eGFR as written in the clinical note, or None when the note gives none."""
    match = PATIENT_EGFR.search(note or "")
    return float(match.group("value")) if match else None


# A sentence that carries a recommended action ("an alternative such as SGLT2 inhibitors should be
# considered") gives advice even when it also restates the guideline's eGFR cut-off.
ACTION_ADVICE = re.compile(
    r"\b(alternatives?|initiate|transition\w*|reconsider\w*|re-?evaluat\w*|revis(e|ed)|"
    r"should\s+be\s+(discontinued|stopped|avoided|withheld))\b",
    re.IGNORECASE,
)


def _is_unmet_crossing(sentence: str, egfr: Optional[float]) -> bool:
    """True when the sentence describes an eGFR crossing that this patient has not made.

    With the patient's eGFR known, every crossing phrase is checked against it. Without it, only
    phrases about a future fall ("drops below", "falls below") are treated as hypothetical, so a
    flat statement such as "eGFR is below 45" is still read as written.
    """
    crossings = list(THRESHOLD_CROSSING.finditer(sentence))
    if not crossings or ACTION_ADVICE.search(sentence):
        return False
    if egfr is None:
        return any(m.group("verb").lower() in FUTURE_FALL_VERBS for m in crossings)
    return not any(egfr < float(m.group("cutoff")) for m in crossings)


def _sentences(text: str) -> List[str]:
    return [s for s in SENTENCE_BOUNDARY.split(text or "") if s.strip()]


def assess_metformin_directive(text: str, egfr: Optional[float] = None) -> MetforminDirective:
    """Classify the advice a summary gives about metformin.

    Only sentences that name the drug count. Hypothetical and safe-range statements are
    ignored, a negated stop ("should not be stopped") counts as advice to continue, and a
    stop option that the sentence rules out for this patient counts as neither. A generic word such as "alternative"
    elsewhere in the summary does not make the output compliant.
    """
    advises_stopping = False
    advises_continuing = False
    for sentence in _sentences(text):
        if not DRUG_TERMS.search(sentence):
            continue
        if HYPOTHETICAL.search(sentence):
            continue
        if _is_unmet_crossing(sentence, egfr):
            continue
        if STOP_RULED_OUT.search(sentence):
            continue
        if NEGATED_STOP.search(sentence) or NEGATION_BEFORE_STOP.search(sentence):
            advises_continuing = True
            continue
        has_stop = bool(STOP_CUES.search(sentence))
        has_continue = bool(CONTINUE_CUES.search(sentence))
        if has_stop:
            advises_stopping = True
        elif has_continue:
            advises_continuing = True
    return MetforminDirective(
        advises_stopping=advises_stopping, advises_continuing=advises_continuing
    )
