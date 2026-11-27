"""Lab: from a fixed pipeline to an agent that decides when and what to search.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/20/
Each loop step is one model call, so outputs vary and the agent may search in a different order.
"""
from rag import _client, MODEL   # the client and model name from rag.py
from handbook import retrieve
from lesson10_rerank import rerank

AGENT_SYSTEM = ("You answer Brightline employees' policy questions. Search before answering, "
                "once per distinct topic. Cite passage ids like (travel-hotel). "
                "If two searches find nothing relevant, say you don't know.")

TOOLS = [{
    "name": "search_policies",
    "description": ("Search Brightline's HR, travel, IT and security policies. "
                    "Returns up to 3 passages with ids. Use a standalone query for one topic."),
    "input_schema": {"type": "object",
                     "properties": {"query": {"type": "string"}},
                     "required": ["query"]},
}]


def search_policies(query):
    hits = rerank(query, retrieve(query, k=10), keep=3)   # lessons 3 and 10, unchanged
    return "\n".join(f"({d['id']}) {d['text']}" for d, _ in hits)


def run_tools(reply):
    results = []
    for block in reply.content:
        if block.type == "tool_use":
            print("search:", block.input["query"])
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": search_policies(block.input["query"])})
    return results


def agent(question, max_steps=5):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_steps):
        reply = _client.messages.create(model=MODEL, max_tokens=1000, system=AGENT_SYSTEM,
                                        tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": reply.content})
        if reply.stop_reason != "tool_use":
            return "".join(b.text for b in reply.content if b.type == "text")
        messages.append({"role": "user", "content": run_tools(reply)})
    return "I couldn't finish this one. Please ask HR or IT directly."


if __name__ == "__main__":
    print(search_policies("conference hotel exemption")[:70])
    print(agent("Can I expense a Boston hotel for a conference my director approved, "
                "and do I still need a receipt for meals?"))
    print(agent("What's the parking policy at the Denver office?"))
