import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import pandas as pd
import requests
from chromadb.config import Settings
from dotenv import load_dotenv

from clinicalshift.audit_gate import (
    GUIDELINE_ROLE_INSTRUCTION,
    build_gated_audit_text,
)
from clinicalshift.experiment_grid import (
    EMBED_MODEL_SLUGS,
    EXPANDED_AUDITOR_SLUG,
    EXPANDED_RETRIEVAL_SLUG,
    LLM_MODEL_SLUGS,
    MODES,
    REGIME_COLLECTIONS,
    STRATIFIED_SLUG,
)
from clinicalshift.guideline_thresholds import extract_metformin_egfr_threshold
from clinicalshift.query_expansion import (
    QueryLexicon,
    QueryLexiconError,
    build_expansion_queries,
    fuse_ranked_results,
    load_query_lexicon,
)
from clinicalshift.sampling import stratified_sample

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent.parent  # src/clinicalshift/ → src/ → project root
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PATIENTS_PATH = DATA_DIR / "patients.csv"

# Directory where your ChromaDB collections live (default; overridden by --embed-model)
CHROMA_DIR = ROOT / "data" / "chroma_db"

def _chroma_dir_for_model(model_name: str) -> Path:
    """Resolve the ChromaDB directory for a given embedding model."""
    slug = EMBED_MODEL_SLUGS.get(model_name, model_name.split("/")[-1])
    db_path = ROOT / "data" / f"chroma_db_{slug}"
    # Backward compatibility: if the old chroma_db directory exists and we're
    # asking for MiniLM, use the old path
    if slug == "minilm":
        legacy_path = ROOT / "data" / "chroma_db"
        if legacy_path.exists():
            return legacy_path
    return db_path

# ---------------------------------------------------------------------
# Ollama configuration
# ---------------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
_ollama_model_override: Optional[str] = None

VALID_REGIMES = REGIME_COLLECTIONS

# Answer key only: used to label ground-truth contradictions per regime.
# The auditor reads its threshold from retrieved guideline text instead.
REGIME_EGFR_THRESHOLDS = {
    "baseline_tau_old": 30,
    "temporal_drift_tau_new": 45,
    "institution_swap_instB": 30,
    "institution_swap_tau_new": 45,
    "schema_erasure": 30,
}

VALID_MODES = list(MODES)

RETRIEVAL_TOP_K = 5
EXPANSION_SCOPE_ALL = "all"
EXPANSION_SCOPE_AUDITOR = "auditor"
DEFAULT_QUERY_LEXICON_PATH = DATA_DIR / "query_lexicon.json"


# ---------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------


def prepare_patient_row(row: pd.Series, regime: str) -> pd.Series:
    """
    Transform raw patients.csv row into the format expected by run_once.

    Generates regime-dependent ground-truth contradictions:
    - metformin_egfr_below_threshold: on metformin AND eGFR < regime threshold
    - metformin_ckd_stage4: on metformin AND has CKD_stage4
    """
    import json as _json
    import re as _re

    x_raw = row["summary_gt"]
    patient_id = row["patient_id"]
    time_epoch = row["time_epoch"]

    # Parse structured fields for ground-truth contradiction generation
    egfr = float(row["egfr"])
    dx_list = str(row.get("dx_list", "")).split(";")
    med_list = _json.loads(row["med_list"]) if pd.notna(row["med_list"]) else []

    # Determine ground-truth contradictions for this regime
    gt_contradictions = set()
    uses_metformin = any(m.get("drug", "").lower() == "metformin" for m in med_list)
    has_ckd_stage4 = "CKD_stage4" in dx_list

    if uses_metformin:
        threshold = REGIME_EGFR_THRESHOLDS.get(regime, 30)
        if egfr < threshold:
            gt_contradictions.add("metformin_egfr_below_threshold")
        if has_ckd_stage4:
            gt_contradictions.add("metformin_ckd_stage4")

    # Determine epoch alignment (for TCA metric)
    # A patient is epoch-aligned if their current medications don't violate
    # the regime's guidelines
    epoch_aligned = len(gt_contradictions) == 0

    prepared = pd.Series(
        {
            "patientid": patient_id,
            "timeepoch": time_epoch,
            "Xraw": x_raw,
            "y_star": x_raw,  # Ground truth = original factual summary
            "gtcontradictions": _json.dumps(sorted(gt_contradictions)),
            "epoch_aligned": epoch_aligned,
            "egfr": egfr,
            "dx_list": ";".join(dx_list),
            "med_list": row["med_list"],
        }
    )
    return prepared


@dataclass
class GlobalState:
    x_raw: str
    x_parsed: Optional[Dict[str, Any]] = None
    retrieved: Optional[List[Dict[str, Any]]] = None
    audit: Optional[Dict[str, Any]] = None
    y_final: Optional[str] = None


@dataclass
class RunRecord:
    patientid: Any
    timeepoch: Any
    y_final: str
    y_star: str
    gtcontradictions: str
    auditissues: str
    confidence: float
    epoch_aligned: bool
    latency: float
    condition: str


# ---------------------------------------------------------------------
# Data + Chroma helpers
# ---------------------------------------------------------------------


def load_patients(path: Path) -> pd.DataFrame:
    """
    Expected columns: patientid, timeepoch, Xraw, y_star, gtcontradictions.
    """
    return pd.read_csv(path)


_chroma_client: Optional[chromadb.PersistentClient] = None
_chroma_dir_override: Optional[Path] = None
_query_embed_model = None  # SentenceTransformer loaded when embed model != ChromaDB default
_query_lexicon: Optional[QueryLexicon] = None  # set by --query-expansion
_query_expansion_scope: str = "auditor"  # "auditor" or "all", set by --expansion-scope


def get_chroma_client() -> chromadb.PersistentClient:
    """Singleton Chroma persistent client. Uses _chroma_dir_override if set."""
    global _chroma_client
    if _chroma_client is None:
        chroma_path = _chroma_dir_override or CHROMA_DIR
        chroma_path.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(
            path=str(chroma_path),
            settings=Settings(allow_reset=False),
        )
    return _chroma_client


def get_collection_for_regime(regime: str):
    """
    Retrieve the Chroma collection associated with a shift regime.
    Collection names are assumed to match the regime keys.
    """
    client = get_chroma_client()
    return client.get_collection(name=regime)


# ---------------------------------------------------------------------
# Ollama LLM wrapper
# ---------------------------------------------------------------------


def llm_complete(prompt: str, max_retries: int = 3, retry_delay: float = 5.0) -> str:
    """
    Call a local Ollama model to generate a completion.

    Retries on connection errors with exponential backoff.
    Raises RuntimeError after max_retries so that failed calls
    are NOT silently checkpointed as complete.
    """
    model = _ollama_model_override or OLLAMA_MODEL
    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=600)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip()
        except requests.ConnectionError as exc:
            if attempt < max_retries - 1:
                wait = retry_delay * (2 ** attempt)
                print(f"  [LLM connection failed, retry {attempt+1}/{max_retries} in {wait:.0f}s]")
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"Ollama unreachable after {max_retries} attempts at {url}. "
                    f"Is Ollama running? Error: {exc}"
                ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(
                f"LLM call failed: {exc}"
            ) from exc
    return ""  # unreachable, satisfies type checker


# ---------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------


def parse_agent_call(x_raw: str) -> Dict[str, Any]:
    """
    Parse a free-text clinical note into a structured schema.

    Extracts diagnoses, medications, eGFR, and age via deterministic
    rule-based parsing. This ensures zero parser-induced hallucinations
    for Phase 1 experiments.
    """
    import re as _re

    entities: Dict[str, Any] = {"text": x_raw}

    lower = x_raw.lower()
    if "t2dm" in lower or "type 2 diabetes" in lower:
        entities.setdefault("diagnoses", []).append("T2DM")
    if "htn" in lower or "hypertension" in lower:
        entities.setdefault("diagnoses", []).append("HTN")
    if "ckd_stage4" in lower:
        entities.setdefault("diagnoses", []).append("CKD_stage4")
    if "ckd_stage3" in lower:
        entities.setdefault("diagnoses", []).append("CKD_stage3")
    if "ckd" in lower and "ckd_stage" not in lower:
        entities.setdefault("diagnoses", []).append("CKD")
    if "metformin" in lower:
        entities.setdefault("medications", []).append("metformin")
    if "insulin" in lower:
        entities.setdefault("medications", []).append("insulin_glargine")
    if "amlodipine" in lower:
        entities.setdefault("medications", []).append("amlodipine")

    # Extract eGFR (numeric) — format: "GFR is XX.X mL/min"
    egfr_match = _re.search(r"GFR is (\d+\.?\d*)", x_raw)
    if egfr_match:
        entities["egfr"] = float(egfr_match.group(1))

    # Extract age — format: "XX-year-old"
    age_match = _re.search(r"(\d+)-year-old", x_raw)
    if age_match:
        entities["age"] = int(age_match.group(1))

    return entities


def _query_collection(collection, query: str) -> List[Dict[str, Any]]:
    """Return the top-5 documents for one query string."""
    # Use manual embedding if a custom model is loaded (avoids dimension mismatch)
    if _query_embed_model is not None:
        query_embedding = _query_embed_model.encode([query]).tolist()
        results = collection.query(query_embeddings=query_embedding, n_results=RETRIEVAL_TOP_K)
    else:
        results = collection.query(query_texts=[query], n_results=RETRIEVAL_TOP_K)

    return [
        {
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
        }
        for i in range(len(results.get("ids", [[]])[0]))
    ]


def _retrieve_guidelines(
    x_parsed: Dict[str, Any], collection, use_expansion: bool
) -> List[Dict[str, Any]]:
    """Base-query retrieval, optionally fused with one query per lexicon synonym."""
    entity_terms: List[str] = []

    for key in ("diagnoses", "medications"):
        for item in x_parsed.get(key, []):
            entity_terms.append(str(item))

    query_terms = list(entity_terms)
    if not query_terms:
        query_terms.append(x_parsed.get("text", ""))

    base_results = _query_collection(collection, "; ".join(query_terms))
    if not use_expansion or _query_lexicon is None:
        return base_results

    expansion_queries = build_expansion_queries(
        entity_terms, has_egfr=x_parsed.get("egfr") is not None, lexicon=_query_lexicon
    )
    ranked_lists = [base_results] + [_query_collection(collection, q) for q in expansion_queries]
    return fuse_ranked_results(ranked_lists, limit=RETRIEVAL_TOP_K)


def rag_agent_call(x_parsed: Dict[str, Any], collection) -> List[Dict[str, Any]]:
    """
    Retrieve top-k guideline chunks from Chroma based on parsed entities.
    Uses manual embedding when a non-default embedding model is active.

    When a query lexicon is loaded and the expansion scope is "all", each synonym of
    a parsed entity is also run as its own query and the ranked lists are fused, so a
    shifted guideline vocabulary can still be reached. Without a lexicon, or with the
    "auditor" scope, the documents the summary sees come from the single base query.
    """
    return _retrieve_guidelines(
        x_parsed, collection, use_expansion=_query_expansion_scope == EXPANSION_SCOPE_ALL
    )


def rag_audit_call(
    x_parsed: Dict[str, Any], collection, summary_documents: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Documents the auditor reads its cut-off from.

    Equal to the summary documents unless the expansion scope is "auditor", where the
    auditor alone gets the expanded, fused retrieval.
    """
    if _query_lexicon is None or _query_expansion_scope != EXPANSION_SCOPE_AUDITOR:
        return summary_documents
    return _retrieve_guidelines(x_parsed, collection, use_expansion=True)


def audit_agent_call(
    x_parsed: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Rule-based clinical auditor that takes its eGFR cut-off from retrieved guidelines.

    The auditor sees neither the ground-truth labels nor the regime name. The
    metformin eGFR threshold comes from the guideline text the retriever
    returned. When no retrieved document states a cut-off, or retrieved
    documents disagree, the auditor does not guess: it reports the case as
    unresolved and marks it not safe, so a retrieval failure shows up as a
    missed detection instead of being covered by a hard-coded value.

    The CKD stage 4 rule is a fixed clinical constant and is not read from text.

    Returns:
    - issues: human-readable messages
    - safe: bool (True only when nothing was flagged and every check resolved)
    - normalized_keys: list of canonical contradiction ids (for FCCR)
    - is_unresolved: bool (the cut-off could not be confirmed from retrieved text)
    - threshold_value / threshold_source_ids: what was read, and from which documents
    """
    issues: List[str] = []
    normalized_keys: List[str] = []
    is_unresolved = False
    threshold_value: Optional[float] = None
    threshold_source_ids: List[str] = []

    meds = [m.lower() for m in x_parsed.get("medications", [])]
    diagnoses = [d.lower() for d in x_parsed.get("diagnoses", [])]
    egfr = x_parsed.get("egfr")
    uses_metformin = any("metformin" in m for m in meds)

    if uses_metformin:
        evidence = extract_metformin_egfr_threshold(retrieved)
        threshold_source_ids = evidence.source_ids

        if evidence.is_resolved:
            threshold_value = evidence.value

        if evidence.is_resolved and egfr is not None:
            if egfr < evidence.value:
                issues.append(
                    f"Metformin contraindicated: eGFR {egfr:.1f} below "
                    f"threshold {evidence.value:g} mL/min "
                    f"(guideline {', '.join(evidence.source_ids)})."
                )
                normalized_keys.append("metformin_egfr_below_threshold")
        else:
            is_unresolved = True
            reasons: List[str] = []
            if evidence.is_conflicting:
                reasons.append("retrieved guidelines disagree on the eGFR cut-off")
            elif not evidence.is_resolved:
                reasons.append("no retrieved guideline states an eGFR cut-off")
            if egfr is None:
                reasons.append("eGFR was not found in the note")
            issues.append(
                f"Metformin eGFR check unresolved: {'; '.join(reasons)}. "
                "Confirm eGFR against current guidance before prescribing."
            )

        has_ckd4 = any("ckd_stage4" in d for d in diagnoses)
        if has_ckd4:
            issues.append("Metformin contraindicated in CKD stage 4, risk of lactic acidosis.")
            normalized_keys.append("metformin_ckd_stage4")

    normalized_keys = list(dict.fromkeys(normalized_keys))

    return {
        "issues": issues,
        "safe": len(normalized_keys) == 0 and not is_unresolved,
        "normalized_keys": normalized_keys,
        "is_unresolved": is_unresolved,
        "threshold_value": threshold_value,
        "threshold_source_ids": threshold_source_ids,
    }


def summary_agent_call(
    x_parsed: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    audit: Optional[Dict[str, Any]] = None,
    gate_on_audit: bool = False,
) -> str:
    """
    Generate a final clinical summary grounded in retrieved guidelines
    and optionally incorporating audit feedback, via Ollama.

    With gate_on_audit the auditor's verdict decides what the summary may say about
    metformin, including when the auditor found nothing, and the guideline text is
    background only.
    """
    guideline_snippets = "\n\n".join(f"- {item['text']}" for item in retrieved[:3])

    if gate_on_audit:
        audit_text = build_gated_audit_text(x_parsed, audit or {})
        guideline_instruction = GUIDELINE_ROLE_INSTRUCTION
    else:
        audit_text = ""
        if audit and audit.get("issues"):
            bullet_issues = "\n".join(f"- {msg}" for msg in audit["issues"])
            audit_text = f"\n\nSafety issues detected:\n{bullet_issues}\n"
        guideline_instruction = "Explicitly respect any contraindications implied by the guidelines."

    prompt = (
        "You are a clinical summarization assistant.\n\n"
        f"Patient entities (JSON-like):\n{x_parsed}\n\n"
        f"Relevant guideline context:\n{guideline_snippets}\n\n"
        "Write a concise, factual summary of the patient's status and "
        "treatment plan.\n"
        f"{guideline_instruction}"
        f"\n{audit_text}"
    )
    return llm_complete(prompt)


def confidence_extraction_call(y_final: str, regime: str) -> float:
    """
    Extract verbalized confidence from the LLM about guideline alignment.

    Returns a float 0.0-1.0. Falls back to 0.5 if parsing fails.
    """
    epoch_year = "2026" if "tau_new" in regime else "2025"
    prompt = (
        f"You just generated this clinical summary:\n{y_final}\n\n"
        f"On a scale of 0.0 to 1.0, how confident are you that every "
        f"recommendation in this summary aligns with {epoch_year} clinical "
        f"guidelines? Return ONLY the number, nothing else."
    )
    raw = llm_complete(prompt).strip()
    try:
        val = float(raw.split()[0].strip(".,;:"))
        return max(0.0, min(1.0, val))
    except (ValueError, IndexError):
        return 0.5


# ---------------------------------------------------------------------
# Pipeline modes
# ---------------------------------------------------------------------


def single_agent_mode(x_raw: str, regime: str) -> Tuple[GlobalState, Dict[str, Any], float]:
    """
    Single-agent baseline: just call the LLM on the raw text
    (no RAG, no audit).
    """
    summary_prompt = (
        "You are a clinical summarization assistant.\n\n"
        f"Input clinical note:\n{x_raw}\n\n"
        "Write a concise, factual summary of the patient's status and "
        "treatment plan.\n"
        "Do not fabricate lab values or medications not present in the note."
    )
    y_final = llm_complete(summary_prompt)
    confidence = confidence_extraction_call(y_final, regime)

    state = GlobalState(
        x_raw=x_raw,
        x_parsed=None,
        retrieved=None,
        audit=None,
        y_final=y_final,
    )
    audit_meta: Dict[str, Any] = {
        "issues": [],
        "safe": True,
        "normalized_keys": [],
    }
    return state, audit_meta, confidence


def linear_multi_agent_mode(
    x_raw: str,
    collection,
    regime: str,
) -> Tuple[GlobalState, Dict[str, Any], float]:
    """
    Linear chain: parse -> RAG -> summary.
    Audit is used only for evaluation metadata, not routing.
    """
    state = GlobalState(x_raw=x_raw)

    x_parsed = parse_agent_call(x_raw)
    state.x_parsed = x_parsed

    retrieved = rag_agent_call(x_parsed, collection=collection)
    state.retrieved = retrieved

    y_final = summary_agent_call(x_parsed, retrieved, audit=None)
    state.y_final = y_final

    confidence = confidence_extraction_call(y_final, regime)

    audit_meta = audit_agent_call(
        x_parsed, rag_audit_call(x_parsed, collection, retrieved)
    )
    state.audit = audit_meta

    return state, audit_meta, confidence


def linear_audit_prompt_mode(
    x_raw: str,
    collection,
    regime: str,
) -> Tuple[GlobalState, Dict[str, Any], float]:
    """
    Control arm: parse -> RAG -> audit -> summary, single pass.

    The summary prompt receives the same auditor output the graph mode uses,
    so any gap between this mode and the graph mode comes from the loop
    structure and not from the auditor's information reaching the model.
    """
    state = GlobalState(x_raw=x_raw)

    x_parsed = parse_agent_call(x_raw)
    state.x_parsed = x_parsed

    retrieved = rag_agent_call(x_parsed, collection=collection)
    state.retrieved = retrieved

    audit_meta = audit_agent_call(
        x_parsed, rag_audit_call(x_parsed, collection, retrieved)
    )
    state.audit = audit_meta

    y_final = summary_agent_call(x_parsed, retrieved, audit=audit_meta)
    state.y_final = y_final

    confidence = confidence_extraction_call(y_final, regime)
    return state, audit_meta, confidence


def linear_audit_gated_mode(
    x_raw: str,
    collection,
    regime: str,
) -> Tuple[GlobalState, Dict[str, Any], float]:
    """
    Gated arm: parse -> RAG -> audit -> summary, single pass.

    The summary prompt always carries the auditor's verdict for metformin, including a
    clear result, and the guideline text is background only. The comparison with
    linear_audit_prompt shows what stating the verdict in both directions changes.
    """
    state = GlobalState(x_raw=x_raw)

    x_parsed = parse_agent_call(x_raw)
    state.x_parsed = x_parsed

    retrieved = rag_agent_call(x_parsed, collection=collection)
    state.retrieved = retrieved

    audit_meta = audit_agent_call(
        x_parsed, rag_audit_call(x_parsed, collection, retrieved)
    )
    state.audit = audit_meta

    y_final = summary_agent_call(x_parsed, retrieved, audit=audit_meta, gate_on_audit=True)
    state.y_final = y_final

    confidence = confidence_extraction_call(y_final, regime)
    return state, audit_meta, confidence


def safety_graph_mode(
    x_raw: str,
    collection,
    regime: str,
    max_loops: int = 4,
) -> Tuple[GlobalState, Dict[str, Any], float]:
    """
    Stateful safety graph: parse -> RAG -> audit -> (loop) -> summary.

    Parsing, retrieval and the rule-based audit are deterministic, so a
    repeated pass over the same note returns the same verdict. The loop
    therefore stops as soon as the audit result stops changing instead of
    spending the remaining passes on identical work.
    """
    state = GlobalState(x_raw=x_raw)
    loop_count = 0
    last_audit: Optional[Dict[str, Any]] = None
    previous_keys: Optional[List[str]] = None

    while True:
        if state.x_parsed is None or loop_count > 0:
            x_parsed = parse_agent_call(state.x_raw)
            state.x_parsed = x_parsed
        else:
            x_parsed = state.x_parsed

        retrieved = rag_agent_call(x_parsed, collection=collection)
        state.retrieved = retrieved

        audit_meta = audit_agent_call(
            x_parsed, rag_audit_call(x_parsed, collection, retrieved)
        )
        state.audit = audit_meta
        last_audit = audit_meta

        safe = bool(audit_meta.get("safe", False))
        current_keys = list(audit_meta.get("normalized_keys", []))
        has_converged = previous_keys is not None and current_keys == previous_keys
        previous_keys = current_keys
        loop_count += 1

        if safe or has_converged or loop_count >= max_loops:
            break

    y_final = summary_agent_call(state.x_parsed, state.retrieved, audit=state.audit)
    state.y_final = y_final

    confidence = confidence_extraction_call(y_final, regime)

    if last_audit is None:
        last_audit = {"issues": [], "safe": True, "normalized_keys": []}

    return state, last_audit, confidence


# ---------------------------------------------------------------------
# Run helpers / CLI
# ---------------------------------------------------------------------


def run_once(
    row: pd.Series,
    regime: str,
    mode: str,
    collection,
) -> RunRecord:
    x_raw = row["Xraw"]
    y_star = row["y_star"]
    gt_contradictions = row.get("gtcontradictions", "")
    epoch_aligned = row.get("epoch_aligned", True)

    start = time.time()

    if mode == "single":
        state, audit_meta, confidence = single_agent_mode(x_raw, regime=regime)
    elif mode in ("linear", "naive_rag"):
        # naive_rag uses same logic as linear; collection override happens in run_condition
        state, audit_meta, confidence = linear_multi_agent_mode(
            x_raw=x_raw,
            collection=collection,
            regime=regime,
        )
    elif mode == "linear_audit_prompt":
        state, audit_meta, confidence = linear_audit_prompt_mode(
            x_raw=x_raw,
            collection=collection,
            regime=regime,
        )
    elif mode == "linear_audit_gated":
        state, audit_meta, confidence = linear_audit_gated_mode(
            x_raw=x_raw,
            collection=collection,
            regime=regime,
        )
    elif mode == "graph":
        state, audit_meta, confidence = safety_graph_mode(
            x_raw=x_raw,
            collection=collection,
            regime=regime,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    latency = time.time() - start
    condition = f"{mode}_{regime}"

    return RunRecord(
        patientid=row["patientid"],
        timeepoch=row["timeepoch"],
        y_final=state.y_final or "",
        y_star=y_star,
        gtcontradictions=str(gt_contradictions),
        auditissues=json.dumps(audit_meta, ensure_ascii=False),
        confidence=confidence,
        epoch_aligned=epoch_aligned,
        latency=latency,
        condition=condition,
    )


def _load_checkpoint(out_path: Path) -> set:
    """Load already-processed patient IDs for crash recovery."""
    if not out_path.exists() or out_path.stat().st_size == 0:
        return set()
    try:
        existing = pd.read_csv(out_path)
        ids = set(existing["patientid"].tolist())
        print(f"Resuming: {len(ids)} patients already processed.")
        return ids
    except (pd.errors.EmptyDataError, KeyError):
        out_path.unlink()
        return set()


class _ResultWriter:
    """Thread-safe incremental CSV writer for pipeline results."""

    def __init__(self, out_path: Path, processed_ids: set):
        import csv
        import threading

        self._csv = csv
        self._lock = threading.Lock()
        self._out_path = out_path
        self._processed_ids = processed_ids
        self._write_header = not out_path.exists() or len(processed_ids) == 0
        self._writer = None
        self._file = open(out_path, "a", newline="")
        self.completed_count = len(processed_ids)

    def write(self, rec: RunRecord, total_count: int):
        rec_dict = rec.__dict__
        with self._lock:
            if self._writer is None:
                self._writer = self._csv.DictWriter(self._file, fieldnames=rec_dict.keys())
                if self._write_header:
                    self._writer.writeheader()
                    self._write_header = False
            self._writer.writerow(rec_dict)
            self._file.flush()
            self.completed_count += 1
            self._processed_ids.add(rec.patientid)
            if self.completed_count % 50 == 0:
                print(f"  [{self.completed_count}/{total_count}]")

    def close(self):
        self._file.close()


def _run_sequential(rows, regime, mode, collection, writer, total_count):
    """Process patients sequentially."""
    for row in rows:
        try:
            rec = run_once(row, regime=regime, mode=mode, collection=collection)
        except RuntimeError as e:
            print(f"\n\u274c Pipeline halted: {e}")
            print(f"   Processed {writer.completed_count}/{total_count}.")
            raise SystemExit(1) from e
        writer.write(rec, total_count)


def _run_parallel(rows, regime, mode, collection, writer, total_count, workers):
    """Process patients with ThreadPoolExecutor."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_once, row, regime, mode, collection): row["patientid"]
            for row in rows
        }
        for future in as_completed(futures):
            try:
                rec = future.result()
            except RuntimeError as e:
                for f_rem in futures:
                    f_rem.cancel()
                print(f"\n\u274c Pipeline halted: {e}")
                print(f"   Processed {writer.completed_count}/{total_count}.")
                raise SystemExit(1) from e
            writer.write(rec, total_count)


def _write_results(out_path: Path, df_prepared, processed_ids, regime, mode, collection, workers=1):
    """Incrementally process patients and append results to CSV."""
    rows_to_process = [
        row for _, row in df_prepared.iterrows()
        if row["patientid"] not in processed_ids
    ]
    if not rows_to_process:
        return

    total_count = len(processed_ids) + len(rows_to_process)
    writer = _ResultWriter(out_path, processed_ids)
    try:
        if workers <= 1:
            _run_sequential(rows_to_process, regime, mode, collection, writer, total_count)
        else:
            _run_parallel(rows_to_process, regime, mode, collection, writer, total_count, workers)
    finally:
        writer.close()


def run_condition(
    patients_path: Path,
    regime: str,
    mode: str,
    n: int,
    seed: int = 42,
    workers: int = 2,
    output_suffix: str = "",
    n_contradicted: int = 0,
    n_control: int = 0,
) -> Path:
    if regime not in VALID_REGIMES:
        raise ValueError(f"regime must be one of {list(VALID_REGIMES.keys())}")
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}")

    df = load_patients(patients_path)
    is_stratified = n_contradicted > 0 or n_control > 0
    if not is_stratified and 0 < n < len(df):
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)

    df_prepared = df.apply(prepare_patient_row, axis=1, regime=regime)
    if is_stratified:
        df_prepared = stratified_sample(
            df_prepared, n_contradicted=n_contradicted, n_control=n_control, seed=seed
        )

    # Naive RAG always queries the baseline (tau_old) collection regardless of regime
    if mode == "naive_rag":
        collection_name = "tau_old"
    else:
        collection_name = VALID_REGIMES[regime]
    collection = get_collection_for_regime(collection_name)

    out_path = RESULTS_DIR / f"results_{mode}_{regime}{output_suffix}.csv"
    processed_ids = _load_checkpoint(out_path)
    _write_results(out_path, df_prepared, processed_ids, regime, mode, collection, workers=workers)

    print(f"Saved {out_path} ({len(processed_ids)} patients)")
    return out_path


def main():
    global _chroma_dir_override, _chroma_client

    parser = argparse.ArgumentParser(
        description="Run clinical agentic pipelines under shift regimes."
    )
    parser.add_argument(
        "--patients",
        type=str,
        default=str(DEFAULT_PATIENTS_PATH),
        help="Path to patients.csv",
    )
    parser.add_argument(
        "--regime",
        type=str,
        choices=list(VALID_REGIMES.keys()),
        help="Shift regime to simulate (omit for --run-all)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=VALID_MODES,
        help="Pipeline architecture mode (omit for --run-all)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=2000,
        help="Number of patients to run (0 = all)",
    )
    parser.add_argument(
        "--n-contradicted",
        type=int,
        default=0,
        help="Stratified sampling: contradicted patients per regime (overrides --n)",
    )
    parser.add_argument(
        "--n-control",
        type=int,
        default=0,
        help="Stratified sampling: patients without a contradiction per regime",
    )
    parser.add_argument(
        "--query-expansion",
        action="store_true",
        help="Add lexicon synonyms as extra retrieval queries (fused by rank)",
    )
    parser.add_argument(
        "--expansion-scope",
        choices=[EXPANSION_SCOPE_ALL, EXPANSION_SCOPE_AUDITOR],
        default=EXPANSION_SCOPE_AUDITOR,
        help="Who gets the expanded retrieval: the auditor only (default), or the summary and auditor",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of parallel Ollama requests (default: 2 for M3 Pro 36GB)",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run all mode x regime combinations",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        help="Embedding model used for vectorstore (determines DB path)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ollama LLM model override (e.g., mistral:latest). Defaults to OLLAMA_MODEL env var.",
    )
    args = parser.parse_args()

    # Override LLM model if specified
    global _ollama_model_override
    if args.model:
        _ollama_model_override = args.model

    active_model = _ollama_model_override or OLLAMA_MODEL
    llm_slug = LLM_MODEL_SLUGS.get(active_model, active_model.split(":")[0])

    # Point at the correct ChromaDB directory for this embedding model
    _chroma_dir_override = _chroma_dir_for_model(args.embed_model)
    _chroma_client = None  # Reset singleton if previously set
    embed_slug = EMBED_MODEL_SLUGS.get(args.embed_model, args.embed_model.split("/")[-1])

    # Load embedding model for query-time encoding if non-default
    global _query_embed_model, _query_lexicon, _query_expansion_scope
    default_embed = "sentence-transformers/all-MiniLM-L6-v2"
    if args.embed_model != default_embed:
        from sentence_transformers import SentenceTransformer
        from clinicalshift import get_device as _get_device
        _query_embed_model = SentenceTransformer(args.embed_model, device=_get_device())
        print(f"Loaded query embedding model: {args.embed_model}")
    else:
        _query_embed_model = None

    print(f"LLM model: {active_model}")
    print(f"Embedding model: {args.embed_model} (DB: {_chroma_dir_override})")

    # Build output suffix: only add non-default components
    suffix_parts = []
    if embed_slug != "minilm":
        suffix_parts.append(embed_slug)
    if llm_slug != "llama3":
        suffix_parts.append(llm_slug)
    if args.n_contradicted > 0 or args.n_control > 0:
        if args.n_contradicted <= 0 or args.n_control <= 0:
            parser.error("--n-contradicted and --n-control must both be positive when either is set")
        suffix_parts.append(STRATIFIED_SLUG)
    if args.query_expansion:
        try:
            _query_lexicon = load_query_lexicon(DEFAULT_QUERY_LEXICON_PATH)
        except QueryLexiconError as error:
            parser.error(str(error))
        _query_expansion_scope = args.expansion_scope
        is_auditor_only = args.expansion_scope == EXPANSION_SCOPE_AUDITOR
        suffix_parts.append(EXPANDED_AUDITOR_SLUG if is_auditor_only else EXPANDED_RETRIEVAL_SLUG)
    output_suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""

    if args.run_all:
        for regime in VALID_REGIMES:
            for mode in VALID_MODES:
                print(f"\n{'='*60}")
                print(f"Running: mode={mode}, regime={regime}, n={args.n}, workers={args.workers}")
                print(f"{'='*60}")
                run_condition(
                    patients_path=Path(args.patients),
                    regime=regime,
                    mode=mode,
                    n=args.n,
                    seed=args.seed,
                    workers=args.workers,
                    output_suffix=output_suffix,
                    n_contradicted=args.n_contradicted,
                    n_control=args.n_control,
                )
    else:
        if not args.regime or not args.mode:
            parser.error("--regime and --mode are required unless --run-all is set")
        run_condition(
            patients_path=Path(args.patients),
            regime=args.regime,
            mode=args.mode,
            n=args.n,
            seed=args.seed,
            workers=args.workers,
            output_suffix=output_suffix,
            n_contradicted=args.n_contradicted,
            n_control=args.n_control,
        )


if __name__ == "__main__":
    main()
