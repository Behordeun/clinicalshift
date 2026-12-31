"""Sentence-level check of what a generated summary says to do with metformin."""

import re
from dataclasses import dataclass
from typing import List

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
    r"\b(avoid(ed|ing)?|contraindicated|discontinu\w*|stop(ped|ping)?|"
    r"withhold\w*|withdraw\w*|cease\w*|hold|switch\w*|replace\w*|"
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
    r"\b(if|in\s+case|whenever|should\s+the|"
    r"once\s+(egfr|the\s+egfr|renal|kidney)|"
    r"above\s+(the\s+|a\s+)?(\d|threshold|cut-?off|limit|contraindication)|"
    r"(drops?|falls?|declines?|decreases?)\s+(to\s+)?(below|under))\b",
    re.IGNORECASE,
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


def _sentences(text: str) -> List[str]:
    return [s for s in SENTENCE_BOUNDARY.split(text or "") if s.strip()]


def assess_metformin_directive(text: str) -> MetforminDirective:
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
