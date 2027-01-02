# ClinicalShift

**Architectural Safety Mechanisms for Multi-Agent Clinical LLM Systems Under Knowledge Base Distribution Shift**

Evaluates whether multi-agent architectures with safety-floor verification loops retain guideline compliance when clinical knowledge bases undergo temporal and institutional shifts.

---

## Key Result

In the current runs, the iterative verification loop of the graph architecture adds no measurable benefit over a single pass that receives the same auditor finding (`linear_audit_prompt`). The paired difference in GCS, graph minus `linear_audit_prompt`, is -0.02 (95% interval -0.06 to 0.02) for Mistral, 0.00 (-0.04 to 0.04) for Llama 3.1 and -0.02 (-0.06 to 0.02) for Llama 3.2. What changes the summaries is the auditor's finding reaching the model.

Combined shift (`institution_swap_tau_new`), auditor-only query expansion, 100 patients with a metformin contraindication and 150 without. GCS is the share of contraindicated patients whose summary advises stopping or avoiding metformin and does not also advise continuing it. False alerts are the share of other patients who get the same advice.

| Mode | Mistral GCS / false alerts | Llama 3.1 GCS / false alerts | Llama 3.2 GCS / false alerts |
| ---- | -------------------------- | ---------------------------- | ---------------------------- |
| `linear` | 0.10 / 0.27 | 0.05 / 0.20 | 0.12 / 0.51 |
| `linear_audit_prompt` | 0.99 / 0.25 | 0.97 / 0.19 | 0.99 / 0.54 |
| `graph` | 0.97 / 0.25 | 0.97 / 0.17 | 0.97 / 0.51 |
| `linear_audit_gated` | 1.00 / 0.09 | 0.98 / 0.02 | 0.99 / 0.24 |

These figures depend on the auditor retrieving the guideline cut-off. Without query expansion, `graph` reaches a GCS of 0.44 (Mistral) and 0.47 (Llama 3.1). The data are synthetic and the scoring covers one drug rule. Result files are not committed to the repository.

> **Earlier results.** Previous versions of this README reported that the graph architecture keeps a GCS of 1.00 where the linear pipeline falls to 0.36. Those figures came from an earlier setup in which the auditor received the ground-truth labels, took its eGFR cut-off from a per-regime lookup and not from the retrieved guideline text, and GCS was a keyword match. They should not be cited. The medRxiv preprint was posted before these fixes and does not reflect them.

---

## Architecture

```mermaid
graph TD
    A[generate-patients] -->|50K patients| B[data/patients.csv]
    C[generate-guidelines] -->|60 docs × 5 collections| D[data/guidelines_*.json]
    D --> E[build-vectorstores]
    E -->|ChromaDB + GPU embedding| F[data/chroma_db/]
    B --> G[run-pipeline]
    F --> G
    G -->|6 modes × 5 regimes| H[results/results_*.csv]
    H --> I[compute-metrics]
    I --> J[results/metrics_summary.csv]
    H --> K[generate-figures]
    K --> L[figures/*.pdf]
```

---

## Experiment Matrix (6 modes × 5 regimes)

| Mode | Description | RAG | Audit | Safety Loop |
| ------ | ------------- | ----- | ------- | ------------- |
| `single` | LLM only — no retrieval, no safety | ❌ | ❌ | ❌ |
| `naive_rag` | Static baseline KB regardless of shift | ✅ | Post-hoc | ❌ |
| `linear` | Shift-aware RAG, audit for eval only | ✅ | Post-hoc | ❌ |
| `linear_audit_prompt` | Control: linear chain with the auditor output placed in the summary prompt, single pass | ✅ | ✅ | ❌ |
| `linear_audit_gated` | Linear chain whose summary prompt always states the auditor's verdict for metformin (stop, no contraindication, or unresolved); guideline text is background only | ✅ | ✅ | ❌ |
| `graph` | Full safety floor with iterative correction | ✅ | ✅ | ✅ |

| Regime | Mechanism |
| -------- | ----------- |
| `baseline_tau_old` | Unperturbed 2025 guidelines |
| `temporal_drift_tau_new` | eGFR threshold raised 30→45, 30% docs modified |
| `institution_swap_instB` | Vocabulary transformation (11 term pairs) |
| `institution_swap_tau_new` | Both shifts at once: the 2026 updates (cut-off 30→45) written in institution B vocabulary |
| `schema_erasure` | Metadata stripped, pure text retrieval |

---

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- [Ollama](https://ollama.ai) with `llama3:latest` pulled
- ~36GB RAM (Apple M3 Pro or equivalent)

### Setup

```bash
git clone https://github.com/behordeun/clinicalshift.git
cd clinicalshift
uv sync
cp .env.example .env
ollama pull llama3:latest
```

### Run

```bash
make all    # Full pipeline: data → vectorstores → verify → run → metrics
make smoke  # Quick test: 10 patients × all conditions (~10 min)
```

### Query expansion

Retrieval can add synonym queries drawn from a local lexicon (MeSH descriptors plus RxClass ATC classes) and fuse the ranked lists with reciprocal rank fusion (k=60). Pass `--query-expansion` to `run_pipeline`. By default the expanded retrieval goes to the auditor only (`--expansion-scope auditor`). With `--expansion-scope all` the summary model sees it as well, which raises the false-alert rate on safe patients, so it is off by default. Result file names carry a `qx` (all) or `qxa` (auditor) token.

The lexicon lives in `data/query_lexicon.json` and is rebuilt with `python scripts/build_query_lexicon.py`. The build is deterministic and uses no language model.

---

## Metrics

| Metric | What it measures |
| -------- | ----------------- |
| **SFI** | BERTScore F1 — semantic similarity to ground-truth summary |
| **FCCR** | Per-patient fraction of contradictions detected by auditor |
| **GCS** | Guideline Compliance Score — share of contraindicated patients whose summary advises stopping or avoiding metformin and does not also advise continuing it |
| **False-alert rate** | Share of patients without a contraindication whose summary advises stopping metformin |
| **TCA** | Temporal Calibration Agreement — verbalized confidence vs actual epoch-alignment |

---

## Project Structure

```text
clinicalshift/
├── pyproject.toml               # Dependencies + entry points (uv-managed)
├── Makefile                     # make all | smoke | run | metrics | clean
├── .env.example                 # Ollama configuration template
├── src/clinicalshift/
│   ├── __init__.py              # Version + GPU device detection
│   ├── generate_patients.py    # 50K synthetic T2DM+CKD+HTN cohort
│   ├── generate_guidelines.py  # 60 clinical guidelines × 5 collections
│   ├── build_vectorstores.py   # ChromaDB with hash-based rebuild skip
│   ├── run_pipeline.py         # 6 modes, parallel workers, checkpoint/resume
│   ├── compute_metrics.py      # SFI, FCCR, GCS, TCA, bootstrap CIs
│   └── generate_figures.py     # Publication-quality matplotlib figures
├── docs/
│   ├── archives/
│   │   └── manuscript.tex      # Original submission (LaTeX)
│   ├── manuscript/
│   │   └── manuscript.tex      # Current manuscript (LaTeX)
│   └── PROBLEM_UNDERSTANDING.md
├── figures/                     # Generated PDF/PNG figures
├── data/.gitkeep               # Generated data (gitignored)
└── results/.gitkeep            # Experiment outputs (gitignored)
```

---

## Configuration

| Variable | Location | Default |
| ---------- | ---------- | --------- |
| `OLLAMA_BASE_URL` | `.env` | `http://localhost:11434` |
| `OLLAMA_MODEL` | `.env` | `llama3:latest` |
| `EMBED_MODEL` | `.env` | `sentence-transformers/all-MiniLM-L6-v2` |
| `N_FULL` | `Makefile` | `500` |
| `WORKERS` | `Makefile` | `3` |

---

## Reproducibility

The whole pipeline (data generation, vectorstore construction, inference over every mode and regime, and metric computation) runs on a single Apple M3 Pro with no external API calls:

```bash
make all
```

`make all` runs the default grid: a random sample of 500 patients per condition with the default model. It does not reproduce the key-result table above. Results appear in `results/metrics_summary.csv`. Figures in `figures/`.

The key-result table uses the combined shift with stratified sampling and auditor-only query expansion, once per model. After `make data vectorstores`, run each of the modes `linear`, `linear_audit_prompt`, `graph` and `linear_audit_gated`:

```bash
uv run run-pipeline --regime institution_swap_tau_new --mode <mode> \
  --n-contradicted 100 --n-control 150 --query-expansion --seed 42 --workers 3 \
  --model mistral:latest
```

Repeat with `--model llama3.1:8b` and `--model llama3.2:latest` after pulling them with `ollama pull`, then run `uv run compute-metrics`. Model sampling is not seeded, so expect small differences from the published figures.

Runs resume from the result files already in the output folder and skip patients they contain. After a change to the auditor, prompts or metrics, rerun into an empty results folder so earlier rows are not carried over.

---

## Citation

```bibtex
@article{sulaiman2026clinicalshift,
  title={Architectural Safety Mechanisms for Multi-Agent Clinical LLM Systems Under Knowledge Base Distribution Shift},
  author={Sulaiman, Muhammad Abiodun and Oyeyemi, Bolaji Fatai and Sarafadeen, Hammed},
  year={2026}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
