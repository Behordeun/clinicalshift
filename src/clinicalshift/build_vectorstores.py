import hashlib
import json
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Supported embedding models for comparative experiments
SUPPORTED_EMBED_MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": "minilm",
    "NeuML/pubmedbert-base-embeddings": "pubmedbert",
}


def _get_db_dir(model_name: str) -> Path:
    """Each embedding model gets its own ChromaDB directory to avoid conflicts."""
    slug = SUPPORTED_EMBED_MODELS.get(model_name, model_name.split("/")[-1])
    # Backward compatibility: existing MiniLM data lives in chroma_db/
    if slug == "minilm":
        legacy_path = DATA_DIR / "chroma_db"
        if legacy_path.exists():
            return legacy_path
    db_dir = DATA_DIR / f"chroma_db_{slug}"
    db_dir.mkdir(exist_ok=True, parents=True)
    return db_dir


# Default DB path (backward-compatible with existing runs)
DB_DIR = _get_db_dir(EMBED_MODEL_NAME)

COLLECTION_HASHES_FILE = ".collection_hashes.json"

# Stores content hashes to detect when re-embedding is unnecessary
HASH_FILE = DB_DIR / COLLECTION_HASHES_FILE


def get_device() -> str:
    """Detect best available device for embedding inference."""
    from clinicalshift import get_device as _get_device

    return _get_device()


def _compute_hash(guidelines_path: Path, model_name: str) -> str:
    """Hash the guideline content + model name to detect changes."""
    content = guidelines_path.read_bytes()
    h = hashlib.sha256(content)
    h.update(model_name.encode())
    return h.hexdigest()[:16]


def _load_hashes(db_dir: Path) -> dict:
    hash_file = db_dir / COLLECTION_HASHES_FILE
    if hash_file.exists():
        return json.loads(hash_file.read_text())
    return {}


def _save_hashes(hashes: dict, db_dir: Path):
    hash_file = db_dir / COLLECTION_HASHES_FILE
    hash_file.write_text(json.dumps(hashes, indent=2))


def build_collection(
    name: str, guidelines_path: Path, client, model, model_name: str, db_dir: Path, force: bool = False
):
    """Build or rebuild a ChromaDB collection from a guideline JSON file.

    Skips re-embedding if the source content and model haven't changed
    (detected via content hash), unless force=True.
    """
    current_hash = _compute_hash(guidelines_path, model_name)
    stored_hashes = _load_hashes(db_dir)

    if not force and stored_hashes.get(name) == current_hash:
        existing_names = [c.name for c in client.list_collections()]
        if name in existing_names:
            coll = client.get_collection(name)
            print(f"Skipping {name}: unchanged ({coll.count()} docs, hash={current_hash})")
            return coll

    guidelines = json.loads(guidelines_path.read_text())
    texts = [g["text"] for g in guidelines]
    ids = [g["id"] for g in guidelines]
    print(f"Building collection {name} with {len(texts)} docs ({model_name})...")

    embeddings = model.encode(texts, show_progress_bar=True)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=guidelines,
    )

    stored_hashes[name] = current_hash
    _save_hashes(stored_hashes, db_dir)

    return collection


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build ChromaDB vector stores.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild even if content hasn't changed",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=EMBED_MODEL_NAME,
        help=f"Embedding model to use (default: {EMBED_MODEL_NAME})",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Build vectorstores for ALL supported embedding models",
    )
    args = parser.parse_args()

    models_to_build = (
        list(SUPPORTED_EMBED_MODELS.keys()) if args.all_models else [args.embed_model]
    )

    for model_name in models_to_build:
        db_dir = _get_db_dir(model_name)
        device = get_device()
        print(f"\n{'='*60}")
        print(f"Embedding model: {model_name}")
        print(f"DB directory: {db_dir}")
        print(f"Device: {device}")
        print(f"{'='*60}")

        client = chromadb.PersistentClient(path=str(db_dir))
        model = SentenceTransformer(model_name, device=device)

        collections = [
            ("tau_old", DATA_DIR / "guidelines_tau_old.json"),
            ("tau_new", DATA_DIR / "guidelines_tau_new.json"),
            ("instA", DATA_DIR / "guidelines_instA.json"),
            ("instB", DATA_DIR / "guidelines_instB.json"),
            ("instB_new", DATA_DIR / "guidelines_instB_new.json"),
        ]

        for coll_name, path in collections:
            build_collection(
                coll_name, path, client, model, model_name, db_dir, force=args.force
            )

        # Schema erasure: same content as tau_old but with metadata stripped
        schema_erased_path = DATA_DIR / "guidelines_schema_erased.json"
        if not schema_erased_path.exists():
            tau_old_docs = json.loads((DATA_DIR / "guidelines_tau_old.json").read_text())
            erased = [{"id": g["id"], "text": g["text"]} for g in tau_old_docs]
            schema_erased_path.write_text(json.dumps(erased, indent=2))

        build_collection(
            "schema_erased", schema_erased_path, client, model, model_name, db_dir, force=args.force
        )

    print("\nVector stores ready.")


if __name__ == "__main__":
    main()
