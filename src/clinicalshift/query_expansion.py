"""Deterministic query expansion for guideline retrieval.

Expansion uses a fixed lexicon built from public vocabularies (see
scripts/build_query_lexicon.py). It involves no language model, so the same note
always produces the same retrieved documents.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

RRF_CONSTANT = 60
EGFR_CONCEPT_KEY = "eGFR"
CKD_CONCEPT_PREFIX = "CKD"
CKD_CONCEPT_KEY = "CKD"


class QueryLexiconError(ValueError):
    """Raised when the lexicon file is missing or malformed."""


@dataclass(frozen=True)
class QueryLexicon:
    synonyms_by_concept: Mapping[str, Tuple[str, ...]]

    def synonyms_for(self, term: str) -> Tuple[str, ...]:
        """Synonyms for a parsed entity such as 'CKD_stage4', or an empty tuple."""
        if term in self.synonyms_by_concept:
            return self.synonyms_by_concept[term]
        if term.startswith(CKD_CONCEPT_PREFIX):
            return self.synonyms_by_concept.get(CKD_CONCEPT_KEY, ())
        return ()


def load_query_lexicon(path: Path) -> QueryLexicon:
    try:
        payload = json.loads(path.read_text())
        concepts = payload["concepts"]
        synonyms = {
            str(key): tuple(str(s) for s in entry["synonyms"]) for key, entry in concepts.items()
        }
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise QueryLexiconError(
            f"Could not read query lexicon at {path}: {exc}. "
            "Rebuild it with scripts/build_query_lexicon.py."
        ) from exc
    return QueryLexicon(synonyms_by_concept=synonyms)


def build_expansion_queries(
    entity_terms: Sequence[str], has_egfr: bool, lexicon: QueryLexicon
) -> List[str]:
    """Queries to run in addition to the base query: one per distinct synonym."""
    seen = set()
    queries: List[str] = []
    candidates: List[str] = []
    for term in entity_terms:
        candidates.extend(lexicon.synonyms_for(term))
    if has_egfr:
        candidates.extend(lexicon.synonyms_for(EGFR_CONCEPT_KEY))
    for synonym in candidates:
        if synonym not in seen:
            seen.add(synonym)
            queries.append(synonym)
    return queries


def fuse_ranked_results(
    ranked_lists: Sequence[Sequence[Dict[str, Any]]], limit: int
) -> List[Dict[str, Any]]:
    """Reciprocal rank fusion over several ranked result lists.

    Ties break on document id so the output is reproducible.
    """
    scores: Dict[str, float] = {}
    documents: Dict[str, Dict[str, Any]] = {}
    for results in ranked_lists:
        for rank, document in enumerate(results, start=1):
            doc_id = str(document["id"])
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_CONSTANT + rank)
            documents.setdefault(doc_id, document)
    ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
    return [documents[doc_id] for doc_id in ordered[:limit]]
