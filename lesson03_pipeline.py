"""Lab: build the smallest RAG pipeline end to end.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/3/
Run: python lesson03_pipeline.py
"""
import numpy as np
from rag import llm, embed

# Step 1: six policy snippets, embedded
DOCS = [
    {"id": "travel-hotel", "text": "Hotels: up to $250 per night in Tier 1 cities (New York, San Francisco, Chicago, Boston) and $175 elsewhere. Stays above the limit need a director's written approval before booking."},
    {"id": "travel-meals", "text": "Meals on business travel are reimbursed up to $75 per day. Alcohol is not reimbursable. Submit receipts within 30 days."},
    {"id": "it-vpn", "text": "To reset your VPN token, open the Brightline Access app, choose Reset token and confirm with your badge PIN. Error VPN-0x80 means the token expired."},
    {"id": "hr-pto", "text": "Full-time employees accrue 1.5 days of paid time off per month. Up to 10 unused days carry over to the next year."},
    {"id": "hr-remote", "text": "Employees may work remotely up to 3 days a week with manager approval. Contractors follow the terms of their agency contract."},
    {"id": "sec-device", "text": "Report a lost or stolen laptop to the security desk within 1 hour. Do not try to recover data yourself."},
]
vectors = embed([d["text"] for d in DOCS])


# Step 2: find the closest snippets
def retrieve(question, k=2):
    q = embed([question])[0]
    scores = vectors @ q            # cosine similarity, one score per snippet
    top = np.argsort(-scores)[:k]   # indexes of the k highest scores
    return [(DOCS[i], float(scores[i])) for i in top]


# Step 3: put them in the prompt
def build_prompt(question, hits):
    context = "\n".join(
        f"[{n}] ({doc['id']}) {doc['text']}" for n, (doc, _) in enumerate(hits, 1)
    )
    return (
        f"Context:\n{context}\n\nQuestion: {question}\n"
        "Answer using only the context. Cite passages like [1]. "
        "If the context does not contain the answer, say you don't know."
    )


# Step 4: answer
SYSTEM = "You answer Brightline employees' policy questions."


def answer(question, k=2):
    hits = retrieve(question, k)
    print("retrieved:", [doc["id"] for doc, _ in hits])
    return llm(build_prompt(question, hits), system=SYSTEM)


if __name__ == "__main__":
    print(vectors.shape)                     # (6, 384)
    for doc, score in retrieve("How much can I spend on a hotel in Chicago?"):
        print(round(score, 2), doc["id"])    # travel-hotel first
    print(answer("How much can I spend on a hotel in Chicago?"))
    # The issue the lesson ends on: k=1 can only answer half of a two-part question
    print(answer("What's the hotel limit in Denver, and can I expense wine with dinner?", k=1))
