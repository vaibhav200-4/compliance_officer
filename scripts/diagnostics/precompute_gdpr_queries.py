"""Populate the active content-addressed cache for an explicit GDPR article range."""

import argparse

from app.compliance.gdpr_kb import GDPRKnowledgeBase
from app.compliance.gdpr_embeddings import RegulatoryQueryCache
from app.compliance.group_retriever import ComplianceGroupRetriever
from app.core.config import get_settings
from app.integrations.google_embeddings import Embedder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    kb = GDPRKnowledgeBase()
    start, end = kb.validate_article_range(args.start, args.end)
    settings = get_settings()
    retriever = ComplianceGroupRetriever(knowledge_base=kb)
    cache = RegulatoryQueryCache(
        kb.json_path, settings.runtime_dir / "query_embeddings",
        settings.EMBEDDING_MODEL, settings.EMBEDDING_DIMENSION,
    )
    embedder = Embedder()
    count = 0
    for number in range(start, end + 1):
        for group in retriever.get_groups(number):
            cache.get_or_embed(retriever.build_group_query(group), embedder.embed_query)
            count += 1
    print(f"Ready: {count} group query vectors for articles {start}–{end}.")


if __name__ == "__main__":
    main()
