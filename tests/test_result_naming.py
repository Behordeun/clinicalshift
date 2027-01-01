import pytest

from clinicalshift.result_naming import UnknownResultNameError, parse_result_stem


def test_default_config_file_maps_to_llama3_and_minilm():
    cell = parse_result_stem("results_graph_baseline_tau_old")

    assert (cell.mode, cell.regime, cell.llm, cell.embedding) == (
        "graph",
        "baseline_tau_old",
        "llama3",
        "minilm",
    )
    assert cell.is_default_config


def test_llm_suffix_is_read_as_llm_variant():
    cell = parse_result_stem("results_linear_institution_swap_instB_mistral")

    assert cell.llm == "mistral"
    assert cell.embedding == "minilm"
    assert not cell.is_default_config


def test_embedding_suffix_is_read_as_embedding_variant():
    cell = parse_result_stem("results_graph_baseline_tau_old_pubmedbert")

    assert cell.embedding == "pubmedbert"
    assert cell.llm == "llama3"


def test_naive_rag_mode_is_not_split_at_first_underscore():
    cell = parse_result_stem("results_naive_rag_temporal_drift_tau_new")

    assert cell.mode == "naive_rag"
    assert cell.regime == "temporal_drift_tau_new"


def test_longest_mode_prefix_wins_for_linear_audit_prompt():
    cell = parse_result_stem("results_linear_audit_prompt_schema_erasure")

    assert cell.mode == "linear_audit_prompt"
    assert cell.regime == "schema_erasure"


def test_variants_of_the_same_cell_get_distinct_labels():
    labels = {
        parse_result_stem(stem).label
        for stem in (
            "results_graph_baseline_tau_old",
            "results_graph_baseline_tau_old_mistral",
            "results_graph_baseline_tau_old_pubmedbert",
        )
    }

    assert len(labels) == 3, "model and embedding variants must not share a condition label"


def test_unknown_suffix_is_rejected():
    with pytest.raises(UnknownResultNameError):
        parse_result_stem("results_graph_baseline_tau_old_gpt9")


def test_unknown_mode_is_rejected():
    with pytest.raises(UnknownResultNameError):
        parse_result_stem("results_oracle_baseline_tau_old")


def test_embedding_and_llm_slugs_never_overlap():
    from clinicalshift.experiment_grid import EMBED_MODEL_SLUGS, LLM_MODEL_SLUGS

    shared = set(EMBED_MODEL_SLUGS.values()) & set(LLM_MODEL_SLUGS.values())

    assert not shared, f"slugs used for both an embedding and an LLM: {sorted(shared)}"


def test_stratified_token_marks_sampling_and_keeps_labels_distinct():
    random_cell = parse_result_stem("results_graph_baseline_tau_old_mistral")
    stratified = parse_result_stem("results_graph_baseline_tau_old_mistral_strat")

    assert random_cell.sampling == "random" and stratified.sampling == "stratified"
    assert random_cell.label != stratified.label
    assert not stratified.is_default_config


def test_expanded_retrieval_token_is_read_and_kept_out_of_default_config():
    plain = parse_result_stem("results_graph_institution_swap_instB")
    expanded = parse_result_stem("results_graph_institution_swap_instB_mistral_qx")

    assert plain.retrieval == "plain" and expanded.retrieval == "expanded"
    assert plain.label != expanded.label
    assert not expanded.is_default_config


def test_auditor_only_expansion_token_is_distinct_from_full_expansion():
    full = parse_result_stem("results_graph_institution_swap_instB_mistral_qx")
    auditor_only = parse_result_stem("results_graph_institution_swap_instB_mistral_qxa")

    assert full.retrieval == "expanded" and auditor_only.retrieval == "expanded_auditor"
    assert full.label != auditor_only.label
    assert not auditor_only.is_default_config


def test_llama_variants_are_distinct_model_slugs():
    eight_b = parse_result_stem("results_graph_institution_swap_instB_llama31_qxa_strat")
    three_b = parse_result_stem("results_graph_institution_swap_instB_llama32_qxa_strat")

    assert eight_b.llm == "llama31" and three_b.llm == "llama32"
    assert eight_b.label != three_b.label
