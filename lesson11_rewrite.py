"""Rewriting the question before you search: standalone follow-ups, sub-queries, HyDE.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/11/
"""
import json
from rag import llm
from handbook import retrieve


def standalone(history, question):
    prompt = (f"Conversation so far:\n{history}\n\nFollow-up: {question}\n"
              "Rewrite the follow-up as one standalone search query. "
              "Reply with the query only.")
    return llm(prompt).strip()


def sub_queries(question):
    prompt = ("Split this question into the separate search queries needed to answer it. "
              f"Reply with a JSON list of strings only.\n\nQuestion: {question}")
    text = llm(prompt)
    return json.loads(text[text.find("["):text.rfind("]") + 1])   # tolerate text around the JSON


def hyde(question):
    return llm("Write two sentences from a company IT policy that answer: " + question)


if __name__ == "__main__":
    print([doc["id"] for doc, _ in retrieve("and in Denver?")])   # the office page wins
    q = standalone("User: How much can I spend on a hotel in Chicago?\nAssistant: Up to $250 a night [1].",
                   "and in Denver?")
    print(q, [doc["id"] for doc, _ in retrieve(q)])
    parts = sub_queries("What's the hotel limit in Denver, and can I expense wine with dinner?")
    print(parts, {doc["id"] for p in parts for doc, _ in retrieve(p, k=1)})
    fake = hyde("the dongle thing for remote access is dead")
    print(fake[:80], [doc["id"] for doc, _ in retrieve(fake, k=1)])
