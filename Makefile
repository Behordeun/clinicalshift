.PHONY: data vectorstores smoke run metrics verify clean all install

# uv-managed project — use `uv run` to invoke entry points
RUN := uv run
N_SMOKE := 10
N_FULL := 500
SEED := 42
WORKERS := 3

install:
	uv sync
	@echo "=== Dependencies installed ==="

data:
	$(RUN) generate-patients --n 50000 --seed $(SEED)
	$(RUN) generate-guidelines

vectorstores:
	$(RUN) build-vectorstores

verify:
	@echo "=== Verifying retrieval quality ==="
	$(RUN) python -c "import chromadb; c=chromadb.PersistentClient(path='data/chroma_db'); \
	coll=c.get_collection('tau_old'); r=coll.query(query_texts=['metformin eGFR CKD contraindication'],n_results=3); \
	ids=r['ids'][0]; print('tau_old top-3:', ids); assert 't2dm_02' in ids or 't2dm_04' in ids, 'FAIL: critical doc not in top-3'"
	$(RUN) python -c "import chromadb; c=chromadb.PersistentClient(path='data/chroma_db'); \
	coll=c.get_collection('instB'); r=coll.query(query_texts=['metformin eGFR CKD contraindication'],n_results=3); \
	ids=r['ids'][0]; print('instB top-3:', ids); assert 't2dm_02' not in ids and 't2dm_04' not in ids, 'FAIL: vocab shift not working'"
	@echo "=== Verification passed ==="

smoke:
	@echo "=== Smoke test: $(N_SMOKE) patients x all conditions ==="
	$(RUN) run-pipeline --run-all --n $(N_SMOKE) --seed $(SEED) --workers $(WORKERS)
	$(RUN) compute-metrics
	@echo "=== Smoke test complete. Inspect results/ ==="

run:
	@echo "=== Full run: $(N_FULL) patients x all conditions ($(WORKERS) workers) ==="
	$(RUN) run-pipeline --run-all --n $(N_FULL) --seed $(SEED) --workers $(WORKERS)

metrics:
	$(RUN) compute-metrics

clean:
	rm -f results/results_*.csv results/metrics_summary.csv 2>/dev/null || true
	rm -f results/plot_*.png results/plot_*.html 2>/dev/null || true

all: install data vectorstores verify run metrics
	@echo "=== Full pipeline complete ==="

# --- Extended experiments: PubMedBERT comparison ---
PUBMEDBERT := NeuML/pubmedbert-base-embeddings

vectorstores-pubmedbert:
	$(RUN) build-vectorstores --embed-model "$(PUBMEDBERT)"

vectorstores-all:
	$(RUN) build-vectorstores --all-models

run-pubmedbert:
	@echo "=== PubMedBERT comparison: linear + graph under institutional shift ==="
	$(RUN) run-pipeline --regime institution_swap_instB --mode linear --n $(N_FULL) --seed $(SEED) --workers $(WORKERS) --embed-model "$(PUBMEDBERT)"
	$(RUN) run-pipeline --regime institution_swap_instB --mode graph --n $(N_FULL) --seed $(SEED) --workers $(WORKERS) --embed-model "$(PUBMEDBERT)"
	$(RUN) run-pipeline --regime baseline_tau_old --mode linear --n $(N_FULL) --seed $(SEED) --workers $(WORKERS) --embed-model "$(PUBMEDBERT)"
	$(RUN) run-pipeline --regime baseline_tau_old --mode graph --n $(N_FULL) --seed $(SEED) --workers $(WORKERS) --embed-model "$(PUBMEDBERT)"
	@echo "=== PubMedBERT runs complete ==="

# --- Extended experiments: Mistral-7B model diversity ---
MISTRAL_MODEL := mistral:latest

pull-mistral:
	@ollama list | grep -q "$(MISTRAL_MODEL)" && echo "$(MISTRAL_MODEL) already available" || ollama pull $(MISTRAL_MODEL)

run-mistral:
	@echo "=== Mistral-7B comparison: linear + graph under institutional shift ==="
	$(RUN) run-pipeline --regime institution_swap_instB --mode linear --n $(N_FULL) --seed $(SEED) --workers $(WORKERS) --model $(MISTRAL_MODEL)
	$(RUN) run-pipeline --regime institution_swap_instB --mode graph --n $(N_FULL) --seed $(SEED) --workers $(WORKERS) --model $(MISTRAL_MODEL)
	$(RUN) run-pipeline --regime baseline_tau_old --mode linear --n $(N_FULL) --seed $(SEED) --workers $(WORKERS) --model $(MISTRAL_MODEL)
	$(RUN) run-pipeline --regime baseline_tau_old --mode graph --n $(N_FULL) --seed $(SEED) --workers $(WORKERS) --model $(MISTRAL_MODEL)
	@echo "=== Mistral-7B runs complete ==="

# Run all extended experiments (embedding + model diversity)
extended-experiments: vectorstores-pubmedbert pull-mistral run-pubmedbert run-mistral
	@echo "=== All extended experiments complete ==="
