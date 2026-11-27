"""Keyword search vs vector search, and fusing both with reciprocal rank fusion.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/8/
Needs: pip install rank_bm25
"""
import re
import numpy as np
from rank_bm25 import BM25Okapi
from handbook import DOCS as HANDBOOK
from rag import embed

DOCS = HANDBOOK[:8]                    # lab 1's six snippets plus it-wifi and it-printer
tokenize = lambda t: re.findall(r"[a-z0-9-]+", t.lower())
bm25 = BM25Okapi([tokenize(d["text"]) for d in DOCS])
vecs = embed([d["text"] for d in DOCS])


def keyword_top(q, k=2):
    s = bm25.get_scores(tokenize(q))
    return [(DOCS[i]["id"], round(float(s[i]), 2)) for i in np.argsort(-s)[:k]]


def vector_top(q, k=2):
    s = vecs @ embed([q])[0]
    return [(DOCS[i]["id"], round(float(s[i]), 2)) for i in np.argsort(-s)[:k]]


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


if __name__ == "__main__":
    for q in ["What does VPN-0x80 mean?", "Can I stay home on Fridays?"]:
        print(q, "\n  keyword:", keyword_top(q), "\n  vector: ", vector_top(q))
    print(rrf([["A", "B", "C", "D", "E"], ["X", "B", "Y", "Z", "A"]])[:3])   # ['B', 'A', 'X']
