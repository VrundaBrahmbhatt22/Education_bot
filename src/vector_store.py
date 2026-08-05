"""Local embedding and ChromaDB storage utilities for StudyMate AI."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

import chromadb
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "studymate_documents"
CHROMA_DATABASE_PATH = Path(__file__).resolve().parents[1] / "data" / "chroma_db"
EMBEDDING_BATCH_SIZE = 32


class ChunkRecord(TypedDict):
    """A text chunk ready to be embedded and indexed."""

    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    text: str


class IndexingStatistics(TypedDict):
    """Summary of one indexing operation."""

    received: int
    indexed: int
    skipped_duplicates: int
    errors: list[str]


class SearchResult(TypedDict):
    """A clean semantic-search result returned to the application."""

    text: str
    source: str
    page_number: int
    chunk_index: int
    document_set_id: str
    distance: float


class ClearStatistics(TypedDict):
    """Outcome of clearing and recreating the document collection."""

    cleared: bool
    collection_name: str
    removed_existing_collection: bool
    document_set_id: str | None
    error: str | None


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the local Sentence Transformer embedding model.

    The first call loads the model from the local model cache, downloading it if
    necessary. Later calls reuse the same in-memory model instead of loading it
    again, which saves time and memory during a Streamlit session.
    """
    # Sentence Transformers performs all embedding work locally after loading.
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def _get_chroma_client() -> chromadb.PersistentClient:
    """Create a client connected to the project's persistent database folder."""
    CHROMA_DATABASE_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DATABASE_PATH))


def get_chroma_collection() -> Any:
    """Create or open the persistent StudyMate document collection.

    Neither this function nor the client is cached. Every call therefore obtains
    the current collection object, including after ``clear_collection`` replaces
    the previous collection.
    """
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(
    chunks: list[ChunkRecord],
    document_set_id: str,
) -> IndexingStatistics:
    """Embed and store new chunks while skipping IDs already in ChromaDB.

    Embeddings are generated in batches to avoid unnecessary memory usage. Any
    batch that fails is recorded in the returned statistics, while later batches
    are still attempted.

    Args:
        chunks: Page-aware chunk dictionaries produced by the text chunker.
        document_set_id: Fingerprint shared by the active uploaded files.

    Returns:
        Counts for received, indexed, and duplicate chunks, plus error messages.
    """
    statistics: IndexingStatistics = {
        "received": len(chunks),
        "indexed": 0,
        "skipped_duplicates": 0,
        "errors": [],
    }
    if not chunks:
        return statistics
    if not document_set_id.strip():
        statistics["errors"].append("document_set_id is required for indexing.")
        return statistics

    # Ignore empty chunk text because it cannot produce a useful search result.
    non_empty_chunks = [chunk for chunk in chunks if chunk.get("text", "").strip()]
    statistics["skipped_duplicates"] += len(chunks) - len(non_empty_chunks)

    # Keep one occurrence when a deterministic ID appears twice in one request,
    # preventing Chroma from receiving duplicate IDs in a batch.
    unique_chunks = {chunk["chunk_id"]: chunk for chunk in non_empty_chunks}
    valid_chunks = list(unique_chunks.values())
    statistics["skipped_duplicates"] += len(non_empty_chunks) - len(valid_chunks)

    try:
        collection = get_chroma_collection()
        model = get_embedding_model()
    except Exception as error:
        statistics["errors"].append(f"Vector storage could not be initialized: {error}")
        return statistics

    for batch_start in range(0, len(valid_chunks), EMBEDDING_BATCH_SIZE):
        batch = valid_chunks[batch_start : batch_start + EMBEDDING_BATCH_SIZE]

        try:
            batch_ids = [chunk["chunk_id"] for chunk in batch]
            existing_records = collection.get(ids=batch_ids)
            existing_ids = set(existing_records.get("ids", []))
            new_chunks = [chunk for chunk in batch if chunk["chunk_id"] not in existing_ids]
            statistics["skipped_duplicates"] += len(batch) - len(new_chunks)

            if not new_chunks:
                continue

            texts = [chunk["text"].strip() for chunk in new_chunks]

            # The model converts each text chunk into a semantic number vector.
            embeddings = model.encode(
                texts,
                batch_size=EMBEDDING_BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).tolist()

            metadata = [
                {
                    "source": chunk["source"],
                    "page_number": chunk["page_number"],
                    "chunk_index": chunk["chunk_index"],
                    **(
                        {"document_set_id": document_set_id}
                        if document_set_id
                        else {}
                    ),
                }
                for chunk in new_chunks
            ]

            # Chroma stores IDs, original text, metadata, and vectors together.
            collection.add(
                ids=[chunk["chunk_id"] for chunk in new_chunks],
                documents=texts,
                metadatas=metadata,
                embeddings=embeddings,
            )
            statistics["indexed"] += len(new_chunks)

        except Exception as error:
            batch_number = (batch_start // EMBEDDING_BATCH_SIZE) + 1
            statistics["errors"].append(f"Indexing batch {batch_number} failed: {error}")

    return statistics


def search_chunks(
    query: str,
    top_k: int = 5,
    document_set_id: str | None = None,
) -> list[SearchResult]:
    """Find chunks whose meanings are closest to a natural-language query.

    Empty queries, non-positive result limits, empty collections, and database
    failures safely return an empty list.
    """
    clean_query = query.strip()
    clean_document_set_id = (document_set_id or "").strip()
    if not clean_query or top_k <= 0 or not clean_document_set_id:
        return []

    try:
        collection = get_chroma_collection()
        if collection.count() == 0:
            return []

        # Semantic search embeds the question with the same model as the chunks.
        query_embedding = get_embedding_model().encode(
            [clean_query],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0].tolist()

        query_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
            where={"document_set_id": clean_document_set_id},
        )

        documents = query_results.get("documents", [[]])[0]
        metadatas = query_results.get("metadatas", [[]])[0]
        distances = query_results.get("distances", [[]])[0]

        results: list[SearchResult] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            if document is None or metadata is None:
                continue
            results.append(
                {
                    "text": document,
                    "source": str(metadata.get("source", "Unknown document")),
                    "page_number": int(metadata.get("page_number", 0)),
                    "chunk_index": int(metadata.get("chunk_index", 0)),
                    "document_set_id": str(metadata.get("document_set_id", "")),
                    "distance": float(distance),
                }
            )

        return results

    except Exception:
        # Search is a user-facing action, so a storage failure should not crash UI.
        return []


def clear_collection(document_set_id: str | None = None) -> ClearStatistics:
    """Replace only the StudyMate collection with a new empty collection.

    Args:
        document_set_id: Optional fingerprint to attach to the replacement
            collection and use as an additional retrieval filter.

    Returns:
        Clear status describing whether an existing StudyMate collection was
        removed and which document set the empty replacement represents.
    """
    removed_existing_collection = False
    try:
        client = _get_chroma_client()
        collection_names = {
            collection.name if hasattr(collection, "name") else str(collection)
            for collection in client.list_collections()
        }

        removed_existing_collection = COLLECTION_NAME in collection_names
        if removed_existing_collection:
            client.delete_collection(name=COLLECTION_NAME)

        collection_metadata: dict[str, str] = {"hnsw:space": "cosine"}
        if document_set_id:
            collection_metadata["document_set_id"] = document_set_id

        client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata=collection_metadata,
        )
        return {
            "cleared": True,
            "collection_name": COLLECTION_NAME,
            "removed_existing_collection": removed_existing_collection,
            "document_set_id": document_set_id,
            "error": None,
        }

    except Exception as error:
        return {
            "cleared": False,
            "collection_name": COLLECTION_NAME,
            "removed_existing_collection": removed_existing_collection,
            "document_set_id": document_set_id,
            "error": f"The collection could not be cleared: {error}",
        }