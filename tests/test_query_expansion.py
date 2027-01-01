import json
from pathlib import Path

import pytest

from clinicalshift import run_pipeline
from clinicalshift.query_expansion import (
    QueryLexicon,
    QueryLexiconError,
    build_expansion_queries,
    fuse_ranked_results,
    load_query_lexicon,
)

LEXICON = QueryLexicon(
    synonyms_by_concept={
        "metformin": ("Biguanides",),
        "T2DM": ("Type 2 Diabetes", "NIDDM"),
        "CKD": ("Chronic Renal Insufficiency",),
        "eGFR": ("Glomerular Filtration Rate",),
    }
)
REAL_LEXICON_PATH = Path(__file__).resolve().parent.parent / "data" / "query_lexicon.json"


def _doc(doc_id):
    return {"id": doc_id, "text": f"text {doc_id}", "metadata": {}}


class FakeCollection:
    """Returns a fixed ranking per query string and records every query it receives."""

    def __init__(self, rankings, default):
        self.rankings = rankings
        self.default = default
        self.queries = []

    def query(self, query_texts=None, query_embeddings=None, n_results=5):
        query = query_texts[0] if query_texts is not None else "__embedding__"
        self.queries.append(query)
        ids = self.rankings.get(query, self.default)[:n_results]
        return {
            "ids": [ids],
            "documents": [[f"text {i}" for i in ids]],
            "metadatas": [[{} for _ in ids]],
        }


def test_expansion_queries_cover_each_entity_synonym_once():
    queries = build_expansion_queries(["T2DM", "metformin", "CKD_stage3"], True, LEXICON)

    assert queries == [
        "Type 2 Diabetes",
        "NIDDM",
        "Biguanides",
        "Chronic Renal Insufficiency",
        "Glomerular Filtration Rate",
    ]


def test_egfr_synonyms_are_added_only_when_the_note_has_an_egfr():
    queries = build_expansion_queries(["metformin"], False, LEXICON)

    assert queries == ["Biguanides"]


def test_unknown_entities_add_no_queries():
    assert build_expansion_queries(["warfarin"], False, LEXICON) == []


def test_fusion_ranks_documents_found_by_several_queries_first():
    fused = fuse_ranked_results(
        [[_doc("a"), _doc("b")], [_doc("c"), _doc("b")], [_doc("b")]], limit=3
    )

    assert [d["id"] for d in fused] == ["b", "a", "c"]


def test_fusion_breaks_ties_on_document_id_and_respects_the_limit():
    fused = fuse_ranked_results([[_doc("z")], [_doc("a")]], limit=1)

    assert [d["id"] for d in fused] == ["a"]


def test_missing_lexicon_file_reports_how_to_rebuild_it(tmp_path):
    with pytest.raises(QueryLexiconError, match="build_query_lexicon"):
        load_query_lexicon(tmp_path / "absent.json")


def test_lexicon_file_round_trips(tmp_path):
    path = tmp_path / "lexicon.json"
    path.write_text(json.dumps({"concepts": {"metformin": {"synonyms": ["Biguanides"]}}}))

    assert load_query_lexicon(path).synonyms_for("metformin") == ("Biguanides",)


def test_shipped_lexicon_maps_metformin_to_its_drug_class():
    lexicon = load_query_lexicon(REAL_LEXICON_PATH)

    assert "Biguanides" in lexicon.synonyms_for("metformin")
    assert lexicon.synonyms_for("CKD_stage4"), "stage-specific CKD terms use the CKD concept"


@pytest.fixture
def clear_lexicon(monkeypatch):
    monkeypatch.setattr(run_pipeline, "_query_lexicon", None)
    monkeypatch.setattr(run_pipeline, "_query_embed_model", None)


def test_retrieval_without_a_lexicon_runs_only_the_base_query(clear_lexicon):
    collection = FakeCollection({}, ["x1", "x2"])

    results = run_pipeline.rag_agent_call({"diagnoses": ["T2DM"], "medications": ["metformin"]}, collection)

    assert collection.queries == ["T2DM; metformin"]
    assert [d["id"] for d in results] == ["x1", "x2"]


def test_retrieval_with_a_lexicon_reaches_documents_the_base_query_misses(
    clear_lexicon, monkeypatch
):
    monkeypatch.setattr(run_pipeline, "_query_lexicon", LEXICON)
    monkeypatch.setattr(run_pipeline, "_query_expansion_scope", "all")
    collection = FakeCollection(
        {"T2DM; metformin": ["off1", "off2"], "Biguanides": ["target", "off1"]}, ["off3"]
    )

    results = run_pipeline.rag_agent_call(
        {"diagnoses": ["T2DM"], "medications": ["metformin"], "egfr": 40.0}, collection
    )

    assert "target" in [d["id"] for d in results]
    assert collection.queries[0] == "T2DM; metformin"
    assert "Biguanides" in collection.queries


def test_auditor_scope_keeps_summary_documents_on_the_base_query(clear_lexicon, monkeypatch):
    monkeypatch.setattr(run_pipeline, "_query_lexicon", LEXICON)
    monkeypatch.setattr(run_pipeline, "_query_expansion_scope", "auditor")
    collection = FakeCollection(
        {"T2DM; metformin": ["base1", "base2"], "Biguanides": ["target", "base1"]}, ["other"]
    )
    parsed = {"diagnoses": ["T2DM"], "medications": ["metformin"], "egfr": 40.0}

    summary_documents = run_pipeline.rag_agent_call(parsed, collection)
    audit_documents = run_pipeline.rag_audit_call(parsed, collection, summary_documents)

    assert [d["id"] for d in summary_documents] == ["base1", "base2"]
    assert "target" in [d["id"] for d in audit_documents]


def test_full_scope_gives_the_auditor_the_same_documents_without_extra_queries(
    clear_lexicon, monkeypatch
):
    monkeypatch.setattr(run_pipeline, "_query_lexicon", LEXICON)
    monkeypatch.setattr(run_pipeline, "_query_expansion_scope", "all")
    collection = FakeCollection({}, ["x1"])
    parsed = {"diagnoses": ["T2DM"], "medications": ["metformin"]}

    summary_documents = run_pipeline.rag_agent_call(parsed, collection)
    queries_after_summary = len(collection.queries)
    audit_documents = run_pipeline.rag_audit_call(parsed, collection, summary_documents)

    assert audit_documents is summary_documents
    assert len(collection.queries) == queries_after_summary


def test_without_a_lexicon_the_auditor_scope_changes_nothing(clear_lexicon, monkeypatch):
    monkeypatch.setattr(run_pipeline, "_query_expansion_scope", "auditor")
    collection = FakeCollection({}, ["x1"])
    parsed = {"diagnoses": ["T2DM"], "medications": ["metformin"]}

    summary_documents = run_pipeline.rag_agent_call(parsed, collection)

    assert run_pipeline.rag_audit_call(parsed, collection, summary_documents) is summary_documents


def test_expansion_scope_defaults_to_the_auditor_only():
    assert run_pipeline._query_expansion_scope == "auditor"
