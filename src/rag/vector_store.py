"""Vector store backed by ChromaDB with sentence-transformer embeddings."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from src.config import CHROMA_PERSIST_DIR, DATA_DIR, EMBEDDING_MODEL

_COLLECTION_NAME = "olist_orders"
_BATCH_SIZE = 5000


def _query_in_subprocess(
    chroma_dir: str,
    collection_name: str,
    embedding_model: str,
    query: str,
    n_results: int,
    where: dict | None,
) -> list[dict]:
    """Run a ChromaDB query in a subprocess to avoid Rust segfaults in Streamlit.

    ChromaDB 1.x uses a Rust backend that crashes with an access violation
    when its _query method is called from Streamlit's ScriptRunner thread
    on Windows.  Running the query in a separate process isolates the Rust
    code completely.
    """
    script = textwrap.dedent(f"""\
        import json, os, sys
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import chromadb
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        ef = SentenceTransformerEmbeddingFunction(model_name={embedding_model!r})
        client = chromadb.PersistentClient(path={chroma_dir!r})
        col = client.get_or_create_collection(
            name={collection_name!r}, embedding_function=ef,
            metadata={{"hnsw:space": "cosine"}},
        )
        kwargs = {{"query_texts": [{query!r}], "n_results": min({n_results}, col.count() or 1)}}
        where = json.loads({json.dumps(where)!r})
        if where:
            kwargs["where"] = where
        results = col.query(**kwargs)
        hits = []
        for i in range(len(results["ids"][0])):
            hits.append({{
                "id": results["ids"][0][i],
                "text": results["documents"][0][i] if results["documents"] else "",
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {{}},
                "distance": results["distances"][0][i] if results["distances"] else None,
            }})
        print(json.dumps(hits))
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Subprocess query failed: {result.stderr}")
    return json.loads(result.stdout)


class VectorStore:
    """Thin wrapper around a ChromaDB collection for order documents."""

    def __init__(self) -> None:
        CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        self._ef = SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL,
        )
        self._client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, docs: list[dict], force: bool = False) -> int:
        """Add documents to the collection in batches.

        Each doc must have keys: id, text, metadata.
        Returns the number of documents upserted.
        """
        if not force and self._collection.count() > 0:
            print(
                f"Collection already has {self._collection.count()} docs. "
                "Pass force=True to re-ingest."
            )
            return self._collection.count()

        total = 0
        for start in range(0, len(docs), _BATCH_SIZE):
            batch = docs[start : start + _BATCH_SIZE]
            self._collection.upsert(
                ids=[d["id"] for d in batch],
                documents=[d["text"] for d in batch],
                metadatas=[d["metadata"] for d in batch],
            )
            total += len(batch)
            print(f"  Upserted {total}/{len(docs)} documents …")

        return total

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def semantic_search(
        self,
        query: str,
        n_results: int = 100,
        where: dict | None = None,
    ) -> list[dict]:
        """Run a semantic (embedding) search over the collection.

        Uses a subprocess to avoid ChromaDB Rust backend crashes when
        called from non-main threads (e.g. Streamlit).
        """
        import threading
        in_main = threading.current_thread() is threading.main_thread()

        if in_main:
            return self._query_direct(query, n_results, where)
        else:
            return _query_in_subprocess(
                chroma_dir=str(CHROMA_PERSIST_DIR),
                collection_name=_COLLECTION_NAME,
                embedding_model=EMBEDDING_MODEL,
                query=query,
                n_results=n_results,
                where=where,
            )

    def _query_direct(
        self,
        query: str,
        n_results: int = 100,
        where: dict | None = None,
    ) -> list[dict]:
        """Direct ChromaDB query (safe from main thread only)."""
        kwargs: dict = {
            "query_texts": [query],
            "n_results": min(n_results, self._collection.count() or 1),
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        hits: list[dict] = []
        for i in range(len(results["ids"][0])):
            hits.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i] if results["documents"] else "",
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else None,
            })
        return hits

    def hybrid_search(
        self,
        query: str,
        metadata_filters: dict | None = None,
        n_results: int = 200,
    ) -> list[dict]:
        """Hybrid search: semantic query combined with metadata filters.

        This is the primary retrieval method used by agents to find
        orders affected by a disruption.
        """
        return self.semantic_search(
            query=query,
            n_results=n_results,
            where=metadata_filters,
        )

    # ------------------------------------------------------------------
    # Auto-load from datasets/
    # ------------------------------------------------------------------

    def load_from_datasets(self, force: bool = False) -> int:
        """Load CSV files from the datasets directory and ingest into the vector store.

        Checks DATA_DIR for the Olist CSV files, merges them via
        data_loader, and upserts the resulting documents.

        Returns the total document count after ingestion.
        """
        if not force and self._collection.count() > 0:
            print(
                f"Collection already has {self._collection.count()} docs. "
                "Pass force=True to re-ingest."
            )
            return self._collection.count()

        csv_files = list(DATA_DIR.glob("olist_*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No Olist CSV files found in {DATA_DIR}. "
                "Place the dataset CSVs in the 'datasets/' folder."
            )

        from src.data_loader import load_and_merge, build_order_documents

        df = load_and_merge()
        docs = build_order_documents(df)
        return self.ingest(docs, force=True)
