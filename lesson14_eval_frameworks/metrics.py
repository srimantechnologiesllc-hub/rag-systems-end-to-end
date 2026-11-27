"""Retrieval metrics by hand, then the same idea in Ragas. Steps 1 and 2 need no API key.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/14/
Needs: pip install -r requirements.txt   (in this folder)
"""
import asyncio
import math


def hit_rate(ret, rel, k):  return float(any(d in rel for d in ret[:k]))
def precision(ret, rel, k): return sum(d in rel for d in ret[:k]) / k
def recall(ret, rel, k):    return sum(d in rel for d in ret[:k]) / len(rel)
def rr(ret, rel):           return next((1 / r for r, d in enumerate(ret, 1) if d in rel), 0.0)
def ndcg(ret, grades, k):
    dcg = sum(grades.get(d, 0) / math.log2(i + 1) for i, d in enumerate(ret[:k], 1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    return dcg / sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))


RUNS = [(["travel-meals", "travel-hotels", "travel-tiers"], {"travel-hotels": 2, "travel-tiers": 1}),
        (["travel-flights", "travel-meals", "hr-pto"], {"travel-flights": 1}),
        (["travel-hotels", "it-vpn", "hr-pto"], {"travel-meals": 1})]

if __name__ == "__main__":
    # Step 1: each metric over RUNS
    for name, f in [("hit@3", lambda r, g: hit_rate(r, g, 3)), ("precision@3", lambda r, g: precision(r, g, 3)),
                    ("recall@3", lambda r, g: recall(r, g, 3)), ("mrr", rr), ("ndcg@3", lambda r, g: ndcg(r, g, 3))]:
        vals = [round(f(ret, grades), 2) for ret, grades in RUNS]
        print(f"{name:12} {vals}  mean={sum(vals) / len(vals):.2f}")

    # Step 2: Ragas's ID-based metrics, no model needed
    from ragas import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    s = SingleTurnSample(retrieved_context_ids=["travel-meals", "travel-hotels", "travel-tiers"],
                         reference_context_ids=["travel-hotels", "travel-tiers"])
    print(asyncio.run(IDBasedContextPrecision().single_turn_ascore(s)),
          asyncio.run(IDBasedContextRecall().single_turn_ascore(s)))
