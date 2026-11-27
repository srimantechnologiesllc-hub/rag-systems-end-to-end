"""Reranking the top results with a cross-encoder before the model reads them.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/10/
"""
from sentence_transformers import CrossEncoder
from handbook import retrieve

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")   # ~90 MB, runs on CPU


def rerank(question, hits, keep=3):
    ranked = reranker.rank(question, [doc["text"] for doc, _ in hits])
    return [hits[r["corpus_id"]] for r in ranked[:keep]]


if __name__ == "__main__":
    q = "Who has to approve a pricier hotel?"
    print("vector:  ", [(d["id"], round(s, 2)) for d, s in retrieve(q, k=3)])
    print("reranked:", [doc["id"] for doc, _ in rerank(q, retrieve(q, k=10))])
    q = "Can I go over the hotel limit if someone senior says yes?"
    print("reranked:", [doc["id"] for doc, _ in rerank(q, retrieve(q, k=10))])
