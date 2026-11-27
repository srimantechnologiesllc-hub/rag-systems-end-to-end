"""Self-correcting retrieval: grade what came back, retry with HyDE, escalate when unsure.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/21/
"""
from rag import llm
from handbook import retrieve
from lesson10_rerank import rerank
from lesson11_rewrite import hyde
from lesson12_grounded import parse_reply
from lesson13_eval import faithful
import lesson20_agent


def grade(question, hits):
    listing = "\n".join(f"{d['id']}: {d['text']}" for d, _ in hits)
    prompt = (f"Question: {question}\n\nPassages:\n{listing}\n\n"
              "For each passage, does it help answer the question? Reply with JSON only, "
              'mapping id to "relevant", "partial" or "irrelevant".')
    return parse_reply(llm(prompt))


SEEN = []   # every passage the agent was allowed to use this turn


def corrective_search(query, tries=2):
    for _ in range(tries):
        hits = rerank(query, retrieve(query, k=10), keep=3)
        labels = grade(query, hits)
        good = [(d, s) for d, s in hits if labels.get(d["id"]) == "relevant"]
        if good:
            SEEN.extend(good)
            return "\n".join(f"({d['id']}) {d['text']}" for d, _ in good)
        query = hyde(query)
    return "NO_RELEVANT_PASSAGES: tell the user this isn't covered."


lesson20_agent.search_policies = corrective_search   # lesson 20's run_tools() now calls this


def escalate(question):
    print("[stub] HR help desk ticket:", question)   # a real system asks the user first
    return "I couldn't confirm this in Brightline's policies, so I've sent it to the HR help desk."


def answer_or_escalate(question):
    SEEN.clear()
    answer = lesson20_agent.agent(question)
    if SEEN and faithful(answer, SEEN)["supported"]:
        return answer
    return escalate(question)


if __name__ == "__main__":
    q = "Can I bring my dog to the Denver office?"
    print(grade(q, rerank(q, retrieve(q, k=10), keep=3)))
    print(answer_or_escalate(q))
    print(answer_or_escalate("Who has to approve a pricier hotel?"))
