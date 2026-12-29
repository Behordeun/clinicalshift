"""Build data/query_lexicon.json from public vocabularies.

Synonyms come from two sources and are filtered by fixed rules. No entry is added
by hand and nothing is chosen with reference to the guideline text, so the lexicon
cannot be fitted to the vocabulary shift it is later evaluated on.

- MeSH entry terms for the preferred concept of each descriptor (NLM SPARQL endpoint).
- ATC level-4 class names for each drug (NLM RxClass).

Filter rules: drop inverted labels (any label containing a comma), drop labels that
contain parentheses (acronym glosses such as sub-type names), drop labels identical to
the query term ignoring case, keep the rest in alphabetical order.
"""

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Dict, List

import requests

MESH_SPARQL_URL = "https://id.nlm.nih.gov/mesh/sparql"
RXCLASS_URL = "https://rxnav.nlm.nih.gov/REST/rxclass/class/byDrugName.json"
REQUEST_TIMEOUT_SECONDS = 30

# Parsed-entity key -> MeSH descriptor id.
MESH_CONCEPTS: Dict[str, str] = {
    "T2DM": "D003924",
    "CKD": "D051436",
    "HTN": "D006973",
    "eGFR": "D005919",
}

# Parsed-entity key -> drug name looked up in RxClass.
DRUG_CONCEPTS: Dict[str, str] = {
    "metformin": "metformin",
    "insulin_glargine": "insulin glargine",
    "amlodipine": "amlodipine",
}

# Class types that name a pharmacologic group at ATC level 4.
ATC_CLASS_TYPE = "ATC1-4"
# Combination-product classes describe products, not the drug's own class.
COMBINATION_CLASS_MARKERS = ("combination",)

SPARQL_TEMPLATE = (
    "PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#> "
    "PREFIX mesh: <http://id.nlm.nih.gov/mesh/> "
    "SELECT DISTINCT ?label WHERE {{ mesh:{descriptor} meshv:preferredConcept ?c . "
    "?c (meshv:preferredTerm|meshv:term) ?t . ?t meshv:prefLabel ?label }}"
)


def filter_labels(labels: List[str], query_term: str) -> List[str]:
    kept = {
        label.strip()
        for label in labels
        if "," not in label
        and "(" not in label
        and label.strip().lower() != query_term.lower()
    }
    return sorted(kept)


def fetch_mesh_terms(descriptor: str) -> List[str]:
    response = requests.get(
        MESH_SPARQL_URL,
        params={"query": SPARQL_TEMPLATE.format(descriptor=descriptor), "format": "JSON"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return [row["label"]["value"] for row in response.json()["results"]["bindings"]]


def fetch_atc_class_names(drug_name: str) -> List[str]:
    response = requests.get(
        RXCLASS_URL,
        params={"drugName": drug_name, "relaSource": "ATC"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    items = response.json().get("rxclassDrugInfoList", {}).get("rxclassDrugInfo", [])
    names = []
    for item in items:
        concept = item["minConcept"]
        class_item = item["rxclassMinConceptItem"]
        is_ingredient = concept["name"].lower() == drug_name.lower()
        is_atc_group = class_item["classType"] == ATC_CLASS_TYPE
        is_combination = any(
            marker in class_item["className"].lower() for marker in COMBINATION_CLASS_MARKERS
        )
        if is_ingredient and is_atc_group and not is_combination:
            names.append(class_item["className"])
    return names


def build_lexicon() -> Dict[str, object]:
    concepts: Dict[str, Dict[str, object]] = {}
    for key, descriptor in MESH_CONCEPTS.items():
        concepts[key] = {
            "source": f"MeSH {descriptor}",
            "synonyms": filter_labels(fetch_mesh_terms(descriptor), key),
        }
    for key, drug_name in DRUG_CONCEPTS.items():
        concepts[key] = {
            "source": f"RxClass ATC level 4 for '{drug_name}'",
            "synonyms": filter_labels(fetch_atc_class_names(drug_name), key),
        }
    return {
        "built_on": date.today().isoformat(),
        "filter_rules": [
            "drop labels containing a comma",
            "drop labels containing parentheses",
            "drop labels equal to the query term ignoring case",
            "keep the rest in alphabetical order",
        ],
        "concepts": concepts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/query_lexicon.json"))
    args = parser.parse_args()

    lexicon = build_lexicon()
    args.output.write_text(json.dumps(lexicon, indent=2, ensure_ascii=False) + "\n")
    for key, entry in lexicon["concepts"].items():
        print(f"{key}: {len(entry['synonyms'])} synonyms")


if __name__ == "__main__":
    main()
