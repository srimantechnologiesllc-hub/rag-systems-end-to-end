"""Troubleshooting a RAG system stage by stage: ingestion, retrieval, ranking or generation?

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/15/
"""
from handbook import DOCS, retrieve
from lesson10_rerank import rerank


def diagnose(question, expected_id, keep=3):
    if not any(d["id"] == expected_id for d in DOCS):
        return "ingestion: the document isn't in the index"
    ranked = [d["id"] for d, _ in rerank(question, retrieve(question, k=20), keep=20)]
    if expected_id not in ranked:
        return "retrieval: indexed, but not in the top 20"
    rank = ranked.index(expected_id) + 1
    if rank > keep:
        return f"ranking: found at rank {rank}, cut by keep={keep}"
    return "generation: the chunk reached the prompt; check prompt, order and answer"


if __name__ == "__main__":
    print(diagnose("Can I stay home on Fridays?", "hr-remote"))
    print(diagnose("Is there free parking at the Denver office?", "facilities-parking"))
    print(diagnose("Who has to approve a pricier hotel?", "travel-hotel"))
