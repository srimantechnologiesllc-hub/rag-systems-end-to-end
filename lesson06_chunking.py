"""Chunking documents so answers survive: fixed-size, overlap, and by heading.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/6/
"""
import numpy as np
from rag import embed

TRAVEL = """# Travel policy
## Hotels
Book through the travel portal. Limits per night: $250 in Tier 1 cities (New York,
San Francisco, Chicago, Boston) and $175 elsewhere. Exceptions: stays above the
limit need a director's written approval before booking.
## Meals
Up to $75 per day. Alcohol is not reimbursable.
## Flights
Economy for flights under 6 hours. Premium economy is allowed above 6 hours."""


def chunk_fixed(text, size=20, overlap=0):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def chunk_by_heading(text, doc_title):
    chunks = []
    for block in text.split("\n## ")[1:]:        # skip the title line
        section, _, body = block.partition("\n")
        chunks.append({"doc": doc_title, "section": section, "text": body.strip()})
    return chunks


CHUNKS = chunk_by_heading(TRAVEL, "Travel policy")


def embed_text(c):                               # title and section go into the vector
    return f"{c['doc']} > {c['section']}: {c['text']}"


vecs = embed([embed_text(c) for c in CHUNKS])


def search(question, k=2):
    scores = vecs @ embed([question])[0]
    return [CHUNKS[i]["section"] for i in np.argsort(-scores)[:k]]


if __name__ == "__main__":
    print("fixed, no overlap:")
    for c in chunk_fixed(TRAVEL):
        print("-", c)                            # the hotel rule is cut mid-list
    print("fixed, overlap 6:")
    for c in chunk_fixed(TRAVEL, size=20, overlap=6):
        print("-", c)
    print([c["section"] for c in CHUNKS])        # ['Hotels', 'Meals', 'Flights']
    print(search("Can I book a $300 hotel in Boston if my director approves?"))
    for q in ["How much can I spend on a hotel in Chicago?",
              "Can I expense wine with dinner?",
              "Do I fly economy to London?"]:
        print(q, "->", search(q, k=1))
