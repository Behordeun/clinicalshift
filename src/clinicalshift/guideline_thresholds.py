"""Read the metformin eGFR cut-off out of retrieved guideline text."""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

DRUG_TERMS = re.compile(r"\b(metformin|biguanides?)\b", re.IGNORECASE)
RENAL_MEASURE_TERMS = re.compile(r"\b(egfr|gfr|estimated\s+renal\s+clearance(\s+rate)?)\b", re.IGNORECASE)
RESTRICTION_TERMS = re.compile(r"\b(contraindicated|avoid)\b", re.IGNORECASE)
BELOW_THRESHOLD = re.compile(
    r"(?:below|under|less\s+than|<)\s*(\d+(?:\.\d+)?)\s*mL/min", re.IGNORECASE
)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ThresholdEvidence:
    """A threshold read from retrieved text, with the documents that stated it."""

    value: Optional[float]
    source_ids: List[str]
    is_conflicting: bool = False

    @property
    def is_resolved(self) -> bool:
        return self.value is not None and not self.is_conflicting


def extract_metformin_egfr_threshold(retrieved: List[Dict[str, Any]]) -> ThresholdEvidence:
    """Find the eGFR value below which retrieved guidelines restrict metformin.

    Returns an unresolved result when nothing was retrieved that states a
    cut-off, and a conflicting result when retrieved documents disagree. The
    caller decides how to handle those cases; this function never guesses.
    """
    values_by_doc: Dict[str, float] = {}
    for item in retrieved:
        for sentence in SENTENCE_BOUNDARY.split(str(item.get("text", ""))):
            if not (
                DRUG_TERMS.search(sentence)
                and RENAL_MEASURE_TERMS.search(sentence)
                and RESTRICTION_TERMS.search(sentence)
            ):
                continue
            match = BELOW_THRESHOLD.search(sentence)
            if match:
                values_by_doc[str(item.get("id", ""))] = float(match.group(1))
                break

    if not values_by_doc:
        return ThresholdEvidence(value=None, source_ids=[])

    distinct = set(values_by_doc.values())
    source_ids = sorted(values_by_doc)
    if len(distinct) > 1:
        return ThresholdEvidence(value=None, source_ids=source_ids, is_conflicting=True)
    return ThresholdEvidence(value=distinct.pop(), source_ids=source_ids)
