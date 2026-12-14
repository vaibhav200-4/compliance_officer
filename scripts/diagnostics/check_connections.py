"""Run minimal live provider checks without writing to the vector index."""

from io import BytesIO
import re
from time import perf_counter
from uuid import uuid4

import requests

from app.core.config import get_settings
from app.integrations.google_embeddings import Embedder
from app.integrations.llm_endpoint_pool import LLMEndpointPool
from app.integrations.pinecone import PineconeManager


def main() -> int:
    settings = get_settings()
    secrets = [
        key.strip()
        for name in ("GROQ_API_KEY", "GROQ_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                     "NVIDIA_NIM_API_KEYS", "PINECONE_API_KEY")
        for key in getattr(settings, name).split(",") if len(key.strip()) > 4
    ]

    def safe(value):
        text = str(value)
        for key in secrets:
            text = text.replace(key, "[redacted]")
        return re.sub(r"https?://[^\s\"']+", "[url]", " ".join(text.split()))[:300]

    def timed(name, function):
        started = perf_counter()
        try:
            detail = function()
        except Exception as error:
            print(f"{name}: FAIL {type(error).__name__}: {safe(error)} ({perf_counter()-started:.2f}s)", flush=True)
            return False
        print(f"{name}: PASS {detail} ({perf_counter()-started:.2f}s)", flush=True)
        return True

    def chat(endpoint):
        response = requests.post(
            endpoint.base_url, headers={"Authorization": f"Bearer {endpoint.api_key}"},
            json={"model": endpoint.model, "messages": [{"role": "user", "content": "Reply with OK."}],
                  "max_tokens": 16}, timeout=20,
        )
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if isinstance(payload, list):
            payload = next((item for item in payload if isinstance(item, dict)), {})
        if not isinstance(payload, dict):
            payload = {}
        if not response.ok or not payload.get("choices"):
            error = payload.get("error", {})
            detail = error.get("message", "") if isinstance(error, dict) else str(error)
            raise RuntimeError(f"HTTP {response.status_code}; {detail or 'no chat choices'}")
        return f"HTTP {response.status_code}, model={endpoint.model}"

    def embeddings():
        vector = Embedder().embed_query("Synthetic diagnostic policy.")
        if len(vector) != settings.EMBEDDING_DIMENSION:
            raise ValueError(f"Unexpected embedding dimension: {len(vector)}")
        return f"{len(vector)} dimensions, model={settings.EMBEDDING_MODEL}"

    def pinecone():
        manager = PineconeManager()
        if manager.index_dimension != settings.EMBEDDING_DIMENSION:
            raise ValueError(f"Index dimensions: {manager.index_dimension}")
        result = manager.similarity_search_by_vector(
            [1.0] + [0.0] * (manager.index_dimension - 1), document_id=str(uuid4()), top_k=1,
        )
        if result.matches:
            raise ValueError("Unexpected match for a fresh document ID.")
        return f"{manager.index_dimension} dimensions, filtered read succeeded"

    def vision():
        from PIL import Image, ImageDraw
        from app.ingestion.extractors.pdf_extractor import PDFExtractor

        image = Image.new("RGB", (320, 80), "white")
        ImageDraw.Draw(image).text((20, 24), "OCR test 123", fill="black")
        with BytesIO() as buffer:
            image.save(buffer, format="PNG")
            transcript = PDFExtractor()._transcribe(buffer.getvalue())
        if "123" not in transcript:
            raise ValueError("The expected synthetic text was not transcribed.")
        return f"model={settings.GEMINI_VISION_MODEL or settings.GEMINI_MODEL}"

    endpoints = LLMEndpointPool.from_env().endpoints_by_provider()
    incomplete = set(("groq", "gemini", "nvidia")) - endpoints.keys()
    for provider in sorted(incomplete):
        print(f"{provider}: SKIPPED missing configuration or disabled by LLM_PROVIDER")
    tasks = [(name, lambda ep=items[0]: chat(ep)) for name, items in endpoints.items()]
    tasks += [("Google embeddings", embeddings), ("Pinecone", pinecone), ("Gemini Vision", vision)]
    # Sequential probes keep usage predictable and avoid counting probe contention as provider behavior.
    results = [timed(name, function) for name, function in tasks]
    return int(bool(incomplete) or not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
