"""Pinecone storage for company-policy document chunks."""
from __future__ import annotations

from threading import Lock
from langchain_core.documents import Document
from pinecone import Pinecone

from app.core.config import get_settings
from app.core.logger import get_logger
from app.integrations.google_embeddings import Embedder

logger = get_logger()

COMPANY_POLICY_NAMESPACE = "company-policy"

class PineconeManager:
    """Store documents in Pinecone using the shared application Embedder."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        settings = get_settings()
        if not settings.PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY environment variable is not set.")
        if not settings.PINECONE_INDEX_NAME:
            raise ValueError("PINECONE_INDEX_NAME environment variable is not set.")

        self._embedder = embedder
        self._embedder_lock = Lock()
        self.client = Pinecone(api_key=settings.PINECONE_API_KEY)

        self.index_description = self.client.describe_index(settings.PINECONE_INDEX_NAME)
        self.index_dimension = self.index_description.dimension
        self.index = self.client.Index(host=self.index_description.host)
        logger.success(f"Connected to Pinecone index '{settings.PINECONE_INDEX_NAME}'.")

    @property
    def embedder(self) -> Embedder:
        with self._embedder_lock:
            if self._embedder is None:
                self._embedder = Embedder()
            return self._embedder

    def add_documents(
        self,
        documents: list[Document],
        *,
        namespace: str = COMPANY_POLICY_NAMESPACE,
    ) -> list[str]:
        """Embed and upsert non-empty documents into an explicit namespace."""
        if not documents:
            return []
        if namespace != COMPANY_POLICY_NAMESPACE:
            raise ValueError("Company-policy ingestion must use namespace 'company-policy'.")

        usable_documents = [doc for doc in documents if doc.page_content.strip()]
        if not usable_documents:
            raise ValueError("No non-empty chunks are available for embedding.")

        texts = [document.page_content for document in usable_documents]
        vectors = []
        for offset in range(0, len(texts), 32):
            batch = texts[offset:offset + 32]
            embedded = self.embedder.embed_documents(batch)
            if len(embedded) != len(batch):
                raise RuntimeError("Embedding response count does not match chunk count.")
            vectors.extend(embedded)
        if any(len(vector) != self.index_dimension for vector in vectors):
            raise ValueError(
                f"Embedding dimension does not match Pinecone index dimension "
                f"({self.index_dimension})."
            )

        vector_ids: list[str] = []
        records = []
        for document, values in zip(usable_documents, vectors):
            chunk_id = document.metadata.get("chunk_id")
            if not chunk_id:
                raise ValueError("Chunk is missing required metadata: chunk_id")
            vector_ids.append(chunk_id)
            records.append(
                {
                    "id": chunk_id,
                    "values": values,
                    "metadata": {
                        **document.metadata,
                        "text": document.page_content,
                    },
                }
            )

        for offset in range(0, len(records), 32):
            batch = records[offset:offset + 32]
            response = self.index.upsert(vectors=batch, namespace=namespace)
            if response.upserted_count != len(batch):
                raise RuntimeError("The vector database did not confirm every policy chunk.")
        logger.success(f"Upserted {len(records)} vectors to namespace '{namespace}'.")
        return vector_ids

    def describe_index_stats(self):
        """Return Pinecone index statistics for connection verification."""
        return self.index.describe_index_stats()

    def has_document(self, document_id: str) -> bool:
        """Check for the first chunk written by the ingestion pipeline."""
        chunk_id = f"{document_id}:0"
        response = self.index.fetch(ids=[chunk_id], namespace=COMPANY_POLICY_NAMESPACE)
        chunk = response.vectors.get(chunk_id)
        return chunk is not None and (chunk.metadata or {}).get("document_id") == document_id

    def similarity_search(
        self,
        query: str,
        *,
        namespace: str = COMPANY_POLICY_NAMESPACE,
        top_k: int = 1,
        document_id: str | None = None,
    ):
        """Search only the company-policy namespace."""
        if namespace != COMPANY_POLICY_NAMESPACE:
            raise ValueError("Company-policy search must use namespace 'company-policy'.")
        vector = self.embedder.embed_query(query)
        return self.similarity_search_by_vector(
            vector,
            namespace=namespace,
            top_k=top_k,
            document_id=document_id,
        )

    def similarity_search_by_vector(
        self,
        vector: list[float],
        *,
        namespace: str = COMPANY_POLICY_NAMESPACE,
        top_k: int = 5,
        document_id: str | None = None,
    ):
        """Search only the company-policy namespace using a supplied vector."""
        if namespace != COMPANY_POLICY_NAMESPACE:
            raise ValueError("Company-policy search must use namespace 'company-policy'.")
        if not vector:
            raise ValueError("Search vector must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        logger.info(
            f"Performing vector-based similarity search in namespace '{namespace}'."
        )
        filters = {"document_id": {"$eq": document_id}} if document_id is not None else None
        return self.index.query(
            vector=vector,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True,
            filter=filters,
        )
