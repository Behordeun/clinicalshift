"""Names that define the experiment grid, shared by the runner and the metrics code."""

from typing import Dict, Tuple

MODES: Tuple[str, ...] = (
    "single",
    "naive_rag",
    "linear",
    "linear_audit_prompt",
    "linear_audit_gated",
    "graph",
)

# Regime name -> vectorstore collection queried under that regime.
REGIME_COLLECTIONS: Dict[str, str] = {
    "baseline_tau_old": "tau_old",
    "temporal_drift_tau_new": "tau_new",
    "institution_swap_instB": "instB",
    "institution_swap_tau_new": "instB_new",
    "schema_erasure": "schema_erased",
}

EMBED_MODEL_SLUGS: Dict[str, str] = {
    "sentence-transformers/all-MiniLM-L6-v2": "minilm",
    "NeuML/pubmedbert-base-embeddings": "pubmedbert",
}

LLM_MODEL_SLUGS: Dict[str, str] = {
    "llama3:latest": "llama3",
    "llama3:8b": "llama3",
    "mistral:latest": "mistral",
    "mistral:7b": "mistral",
    "gemma2:latest": "gemma2",
    "gemma2:9b": "gemma2",
    "llama3.1:8b": "llama31",
    "llama3.1:latest": "llama31",
    "llama3.2:3b": "llama32",
    "llama3.2:latest": "llama32",
}

DEFAULT_EMBED_SLUG = "minilm"

# Result-file token for runs drawn with the contradicted/control stratified sampler.
STRATIFIED_SLUG = "strat"
# Result-file token for runs whose retrieval used the synonym lexicon.
EXPANDED_RETRIEVAL_SLUG = "qx"

# Result-file token for runs where only the auditor used expanded retrieval.
EXPANDED_AUDITOR_SLUG = "qxa"
DEFAULT_LLM_SLUG = "llama3"
