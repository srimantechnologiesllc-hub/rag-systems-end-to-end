"""Measuring a RAG system: recall@k and MRR over an evaluation set, plus an LLM faithfulness judge.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/13/
"""
from rag import llm
from handbook import retrieve
from lesson10_rerank import rerank
from lesson12_grounded import parse_reply

EVAL = [   # eight questions, each with the chunk it should retrieve; real sets have 30-100
    {"q": "How much can I spend on a hotel in Chicago?", "expect": "travel-hotel"},
    {"q": "Who has to approve a pricier hotel?", "expect": "travel-hotel"},
    {"q": "What does VPN-0x80 mean?", "expect": "it-vpn"},
    {"q": "Can I stay home on Fridays?", "expect": "hr-remote"},
    {"q": "Is wine with dinner covered?", "expect": "travel-meals"},
    {"q": "Where do I report a stolen laptop?", "expect": "sec-device"},
    {"q": "Do points from hotel stays belong to me?", "expect": "travel-loyalty"},
    {"q": "the dongle thing for remote access is dead", "expect": "it-vpn"},
]


def score(search, k=3):
    at_1 = at_k = rr = 0
    for case in EVAL:
        ids = search(case["q"])
        at_1 += ids[:1] == [case["expect"]]
        at_k += case["expect"] in ids[:k]
        rr += 1 / (ids.index(case["expect"]) + 1) if case["expect"] in ids else 0
    n = len(EVAL)
    return {"recall@1": round(at_1 / n, 2), f"recall@{k}": round(at_k / n, 2), "mrr": round(rr / n, 2)}


def judge_prompt(context, answer):
    return (f"Context:\n{context}\n\nAnswer:\n{answer}\n\n"
            "Is every claim in the answer supported by the context? Reply with JSON only: "
            '{"supported": true or false, "unsupported": ["claims not in the context"]}')


def faithful(answer, hits):
    context = "\n".join(d["text"] for d, _ in hits)
    return parse_reply(llm(judge_prompt(context, answer)))


if __name__ == "__main__":
    vector_only = lambda q: [d["id"] for d, _ in retrieve(q, k=10)]
    reranked = lambda q: [d["id"] for d, _ in rerank(q, retrieve(q, k=10), keep=10)]
    print("vector  ", score(vector_only))
    print("reranked", score(reranked))
    print(faithful("Hotels are $250 a night in Boston, and you get free parking.",
                   retrieve("Boston hotel", k=2)))
