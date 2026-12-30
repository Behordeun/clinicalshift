"""Read the metformin eGFR cut-off out of retrieved guideline text."""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

DRUG_TERMS = re.compile(r"\b(metformin|biguanides?)\b", re.IGNORECASE)
RENAL_MEASURE_TERMS = re.compile(
    r"\b(egfr|gfr|estimated\s+(glomerular\s+filtration|renal\s+clearance)(\s+rate)?)\b",
    re.IGNORECASE,
)
RESTRICTION_TERMS = re.compile(
    r"\b(contraindicated|avoid(ed)?|not\s+recommended|do\s+not\s+use|"
    r"should\s+not\s+be\s+(used|given|prescribed)|withhold)\b",
    re.IGNORECASE,
)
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


def _document_label(item: Dict[str, Any], position: int) -> str:
    # Documents without an id still need distinct labels so their values are compared.
    return str(item.get("id") or f"document_{position}")


def extract_metformin_egfr_threshold(retrieved: List[Dict[str, Any]]) -> ThresholdEvidence:
    """Find the eGFR value below which retrieved guidelines restrict metformin.

    Every qualifying sentence in every document contributes its cut-off values. A
    sentence that states two different values, or documents that state different
    values, make the evidence conflicting. Nothing retrieved that states a cut-off
    makes it unresolved. The caller decides how to handle both cases; this function
    never guesses.
    """
    values: Set[float] = set()
    source_ids: List[str] = []
    for position, item in enumerate(retrieved):
        found_in_document = False
        for sentence in SENTENCE_BOUNDARY.split(str(item.get("text", ""))):
            if not (
                DRUG_TERMS.search(sentence)
                and RENAL_MEASURE_TERMS.search(sentence)
                and RESTRICTION_TERMS.search(sentence)
            ):
                continue
            matches = BELOW_THRESHOLD.findall(sentence)
            if matches:
                values.update(float(m) for m in matches)
                found_in_document = True
        if found_in_document:
            source_ids.append(_document_label(item, position))

    if not values:
        return ThresholdEvidence(value=None, source_ids=[])

    source_ids = sorted(source_ids)
    if len(values) > 1:
        return ThresholdEvidence(value=None, source_ids=source_ids, is_conflicting=True)
    return ThresholdEvidence(value=next(iter(values)), source_ids=source_ids)
