"""Lab: grounded answers with citations and refusals, and a citation checker.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/12/
"""
import json, re
from rag import llm
from handbook import retrieve

SYSTEM = "You answer Brightline employees' policy questions. You are careful and brief."

RULES = """Rules:
- Answer only from the numbered context, never from outside knowledge.
- After each claim, cite its passage like [2].
- If the context does not answer the question, set "answer" to null.
Reply with JSON only: {"answer": string or null, "citations": [numbers]}"""


def grounded_prompt(question, hits):
    context = "\n".join(f"[{n}] ({d['id']}) {d['text']}" for n, (d, _) in enumerate(hits, 1))
    return f"<context>\n{context}\n</context>\n\nQuestion: {question}\n\n{RULES}"


def parse_reply(text):
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def ask(question, k=3):
    hits = retrieve(question, k)
    reply = parse_reply(llm(grounded_prompt(question, hits), system=SYSTEM))
    return reply, hits


def citation_problems(reply, hits):
    in_text = {int(n) for n in re.findall(r"\[(\d+)\]", reply["answer"] or "")}
    problems = []
    if not in_text <= set(range(1, len(hits) + 1)):
        problems.append("cites a passage that wasn't retrieved")
    if reply["answer"] and not in_text:
        problems.append("answer has no citations")
    if in_text != set(reply["citations"]):
        problems.append("citation list doesn't match the text")
    return problems


if __name__ == "__main__":
    reply, hits = ask("How many unused PTO days carry over?")
    print(reply)
    reply, hits = ask("Is there free parking at the Denver office?")
    print(reply)
    if reply["answer"] is None:
        print("I couldn't find this in Brightline's policies. Try the HR portal.")
    bad = {"answer": "Meals are $75 per day [1], and London has a higher $110 allowance [4].",
           "citations": [1]}
    print(citation_problems(bad, hits))
